mod llm;

use chrono::{DateTime, Utc};
use clap::Parser;
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use futures_util::{SinkExt, StreamExt};
use llm::{LlmAnalysis, LlmClient, MarketSnapshot};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Paragraph, Wrap},
    Terminal,
};
use serde::Deserialize;
use std::{
    collections::VecDeque,
    io,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::Mutex;
use tokio_tungstenite::connect_async;

// ---------------------------------------------------------------------------
// CLI / Config
// ---------------------------------------------------------------------------

#[derive(Parser, Debug, Clone)]
#[command(name = "claw", about = "Polymarket BTC 5-min trading terminal")]
struct Cli {
    /// Polymarket condition_id for the target market
    #[arg(long, env = "POLYMARKET_CONDITION_ID")]
    condition_id: Option<String>,

    /// Token ID to subscribe to (Yes token). Overrides condition_id lookup.
    #[arg(long, env = "POLYMARKET_TOKEN_ID")]
    token_id: Option<String>,

    /// Event slug for RTDS activity feed filtering
    #[arg(long, env = "POLYMARKET_EVENT_SLUG")]
    event_slug: Option<String>,

    /// Polybacktest API key for backtesting strategies
    #[arg(long, env = "POLYBACKTEST_API_KEY")]
    backtest_api_key: Option<String>,

    /// Tick interval in ms for UI refresh
    #[arg(long, default_value_t = 250)]
    tick_ms: u64,

    /// Headless mode: output JSON to stdout instead of TUI (for Railway / server deploy)
    #[arg(long, env = "CLAW_HEADLESS")]
    headless: bool,

    /// Ollama model name for local LLM analysis
    #[arg(long, env = "CLAW_LLM_MODEL", default_value = "qwen2.5-coder:14b")]
    llm_model: String,

    /// Ollama server URL
    #[arg(long, env = "CLAW_OLLAMA_URL", default_value = "http://localhost:11434")]
    ollama_url: String,

    /// LLM analysis interval in seconds (how often to query the model)
    #[arg(long, env = "CLAW_LLM_INTERVAL", default_value_t = 30)]
    llm_interval: u64,

    /// Disable LLM analysis
    #[arg(long, env = "CLAW_NO_LLM")]
    no_llm: bool,
}

// ---------------------------------------------------------------------------
// Gamma API types (market discovery)
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct GammaMarket {
    #[serde(default)]
    condition_id: String,
    #[serde(default)]
    question: String,
    #[serde(default)]
    tokens: Vec<GammaToken>,
    #[serde(default)]
    active: bool,
}

#[derive(Debug, Deserialize)]
struct GammaToken {
    token_id: String,
    outcome: String,
}

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct TradeTick {
    price: f64,
    size: f64,
    side: String,
    ts: DateTime<Utc>,
}

#[derive(Clone)]
struct OrderBookState {
    bids: Vec<(f64, f64)>, // (price, size)
    asks: Vec<(f64, f64)>,
    imbalance_ratio: f64,       // bid_vol / (bid_vol + ask_vol)
    imbalance_alert: bool,      // M.A.S. flag
    imbalance_direction: String, // "BID" or "ASK"
}

impl Default for OrderBookState {
    fn default() -> Self {
        Self {
            bids: Vec::new(),
            asks: Vec::new(),
            imbalance_ratio: 0.5,
            imbalance_alert: false,
            imbalance_direction: String::new(),
        }
    }
}

struct AppState {
    market_question: String,
    _token_id: String,
    last_price: f64,
    price_5min_ago: f64,
    best_bid: f64,
    best_ask: f64,
    sparkline: VecDeque<f64>,   // rolling price history for chart
    trades: VecDeque<TradeTick>, // rolling trade tape
    book: OrderBookState,
    raw_json: VecDeque<String>, // last 20 raw JSON lines
    connected: bool,
    reconnect_count: u32,
    last_update: Instant,
    price_history_5m: VecDeque<(Instant, f64)>, // for 5-min change calc
    status_line: String,
    // RTDS feeds
    btc_ref_price: f64,        // from crypto_prices BTCUSDT
    btc_chainlink_price: f64,  // from crypto_prices_chainlink BTCUSDT
    btc_ref_sparkline: VecDeque<f64>, // rolling BTC reference price history
    rtds_connected: bool,
    rtds_status: String,
    // Binance fastest feed
    binance_btc_price: f64,
    binance_btc_last_update: Instant,
    binance_connected: bool,
    binance_status: String,
    // Edge detection: Binance leads, Polymarket RTDS lags
    edge_signal: EdgeSignal,
    // Backtest
    backtest_api_key: Option<String>,
    // LLM
    llm_analysis: LlmAnalysis,
    llm_connected: bool,
    llm_status: String,
    llm_history: VecDeque<String>, // recent LLM signals for display
}

#[derive(Clone)]
struct EdgeSignal {
    binance_vs_rtds_delta_pct: f64,   // % diff: Binance - RTDS
    binance_vs_rtds_lag_ms: u128,     // time since last RTDS update when Binance moves
    edge_active: bool,                // true when delta exceeds threshold
    edge_direction: String,           // "LONG" or "SHORT" or ""
    edge_strength: f64,               // 0.0-1.0 normalized signal strength
    last_edge_alert: Option<Instant>, // debounce alerts
}

impl Default for EdgeSignal {
    fn default() -> Self {
        Self {
            binance_vs_rtds_delta_pct: 0.0,
            binance_vs_rtds_lag_ms: 0,
            edge_active: false,
            edge_direction: String::new(),
            edge_strength: 0.0,
            last_edge_alert: None,
        }
    }
}

impl AppState {
    fn new(question: String, token_id: String, backtest_api_key: Option<String>) -> Self {
        Self {
            market_question: question,
            _token_id: token_id,
            last_price: 0.0,
            price_5min_ago: 0.0,
            best_bid: 0.0,
            best_ask: 0.0,
            sparkline: VecDeque::with_capacity(120),
            trades: VecDeque::with_capacity(50),
            book: OrderBookState::default(),
            raw_json: VecDeque::with_capacity(25),
            connected: false,
            reconnect_count: 0,
            last_update: Instant::now(),
            price_history_5m: VecDeque::with_capacity(600),
            status_line: "Initializing...".to_string(),
            btc_ref_price: 0.0,
            btc_chainlink_price: 0.0,
            btc_ref_sparkline: VecDeque::with_capacity(120),
            rtds_connected: false,
            rtds_status: "RTDS: waiting...".to_string(),
            binance_btc_price: 0.0,
            binance_btc_last_update: Instant::now(),
            binance_connected: false,
            binance_status: "Binance: waiting...".to_string(),
            edge_signal: EdgeSignal::default(),
            backtest_api_key,
            llm_analysis: LlmAnalysis::default(),
            llm_connected: false,
            llm_status: "LLM: waiting...".to_string(),
            llm_history: VecDeque::with_capacity(10),
        }
    }

    fn snapshot(&self) -> MarketSnapshot {
        let buys = self.trades.iter().filter(|t| t.side.to_uppercase() == "BUY").count();
        let sells = self.trades.iter().filter(|t| t.side.to_uppercase() == "SELL").count();
        MarketSnapshot {
            market_question: self.market_question.clone(),
            price: self.last_price,
            price_5m_ago: self.price_5min_ago,
            change_pct: if self.price_5min_ago > 0.0 {
                ((self.last_price - self.price_5min_ago) / self.price_5min_ago) * 100.0
            } else {
                0.0
            },
            best_bid: self.best_bid,
            best_ask: self.best_ask,
            spread: (self.best_ask - self.best_bid).max(0.0),
            book_imbalance_pct: self.book.imbalance_ratio * 100.0,
            book_direction: self.book.imbalance_direction.clone(),
            book_alert: self.book.imbalance_alert,
            binance_btc: self.binance_btc_price,
            rtds_btc: self.btc_ref_price,
            chainlink_btc: self.btc_chainlink_price,
            edge_active: self.edge_signal.edge_active,
            edge_direction: self.edge_signal.edge_direction.clone(),
            edge_delta_pct: self.edge_signal.binance_vs_rtds_delta_pct,
            edge_strength: self.edge_signal.edge_strength,
            recent_trades_buy: buys,
            recent_trades_sell: sells,
            total_trade_count: self.trades.len(),
        }
    }

    fn push_price(&mut self, price: f64) {
        if price <= 0.0 {
            return;
        }
        self.last_price = price;
        self.last_update = Instant::now();

        // Sparkline (keep last 100 points)
        if self.sparkline.len() >= 100 {
            self.sparkline.pop_front();
        }
        self.sparkline.push_back(price);

        // 5-min history
        let now = Instant::now();
        self.price_history_5m.push_back((now, price));
        // Prune older than 6 min
        while let Some(front) = self.price_history_5m.front() {
            if now.duration_since(front.0) > Duration::from_secs(360) {
                self.price_history_5m.pop_front();
            } else {
                break;
            }
        }
        // Find price ~5 min ago
        let target = now - Duration::from_secs(300);
        self.price_5min_ago = self
            .price_history_5m
            .iter()
            .filter(|(t, _)| *t <= target)
            .last()
            .map(|(_, p)| *p)
            .unwrap_or(price);
    }

    fn push_trade(&mut self, tick: TradeTick) {
        self.push_price(tick.price);
        if self.trades.len() >= 50 {
            self.trades.pop_front();
        }
        self.trades.push_back(tick);
    }

    fn update_book(&mut self, bids: Vec<(f64, f64)>, asks: Vec<(f64, f64)>) {
        self.book.bids = bids;
        self.book.asks = asks;

        if let Some(b) = self.book.bids.first() {
            self.best_bid = b.0;
        }
        if let Some(a) = self.book.asks.first() {
            self.best_ask = a.0;
        }

        // M.A.S. — Market Asymmetry Signal
        let bid_vol: f64 = self.book.bids.iter().map(|(_, s)| s).sum();
        let ask_vol: f64 = self.book.asks.iter().map(|(_, s)| s).sum();
        let total = bid_vol + ask_vol;
        if total > 0.0 {
            self.book.imbalance_ratio = bid_vol / total;
            // Alert when ratio is outside 30-70%
            self.book.imbalance_alert =
                self.book.imbalance_ratio < 0.30 || self.book.imbalance_ratio > 0.70;
            self.book.imbalance_direction = if self.book.imbalance_ratio > 0.70 {
                "BID HEAVY".to_string()
            } else if self.book.imbalance_ratio < 0.30 {
                "ASK HEAVY".to_string()
            } else {
                "BALANCED".to_string()
            };
        }
    }

    fn push_btc_ref_price(&mut self, price: f64) {
        if price <= 0.0 {
            return;
        }
        self.btc_ref_price = price;
        if self.btc_ref_sparkline.len() >= 100 {
            self.btc_ref_sparkline.pop_front();
        }
        self.btc_ref_sparkline.push_back(price);
        self.recalc_edge();
    }

    fn push_binance_price(&mut self, price: f64) {
        if price <= 0.0 {
            return;
        }
        self.binance_btc_price = price;
        self.binance_btc_last_update = Instant::now();
        self.recalc_edge();
    }

    fn recalc_edge(&mut self) {
        // Need both Binance and RTDS prices to detect edge
        if self.binance_btc_price <= 0.0 || self.btc_ref_price <= 0.0 {
            return;
        }

        let delta_pct =
            ((self.binance_btc_price - self.btc_ref_price) / self.btc_ref_price) * 100.0;
        self.edge_signal.binance_vs_rtds_delta_pct = delta_pct;

        // How stale is the RTDS price? (Binance is always fresher)
        // We don't track RTDS update instant separately, but the delta itself is the signal
        self.edge_signal.binance_vs_rtds_lag_ms =
            self.binance_btc_last_update.elapsed().as_millis();

        // Edge threshold: >0.05% divergence is actionable on 5-min markets
        let threshold = 0.05;
        let abs_delta = delta_pct.abs();

        if abs_delta > threshold {
            // Debounce: don't re-alert within 2 seconds
            let should_alert = match self.edge_signal.last_edge_alert {
                Some(last) => last.elapsed() > Duration::from_secs(2),
                None => true,
            };

            if should_alert || self.edge_signal.edge_active {
                self.edge_signal.edge_active = true;
                self.edge_signal.edge_direction = if delta_pct > 0.0 {
                    "LONG".to_string() // Binance higher → market going up → buy Yes
                } else {
                    "SHORT".to_string() // Binance lower → market going down → buy No
                };
                // Strength: 0.0 at threshold, 1.0 at 0.2% delta
                self.edge_signal.edge_strength =
                    ((abs_delta - threshold) / 0.15).clamp(0.0, 1.0);
                self.edge_signal.last_edge_alert = Some(Instant::now());

                // Push edge alert to raw JSON feed for AI agents
                self.push_raw_json(&format!(
                    "{{\"edge_alert\":true,\"direction\":\"{}\",\"delta_pct\":{:.4},\"strength\":{:.2},\"binance\":{:.2},\"rtds\":{:.2}}}",
                    self.edge_signal.edge_direction,
                    delta_pct,
                    self.edge_signal.edge_strength,
                    self.binance_btc_price,
                    self.btc_ref_price,
                ));
            }
        } else {
            self.edge_signal.edge_active = false;
            self.edge_signal.edge_direction.clear();
            self.edge_signal.edge_strength = 0.0;
        }
    }

    fn push_raw_json(&mut self, json: &str) {
        if self.raw_json.len() >= 20 {
            self.raw_json.pop_front();
        }
        // Truncate long lines for display
        let truncated = if json.len() > 300 {
            format!("{}...", &json[..297])
        } else {
            json.to_string()
        };
        self.raw_json.push_back(truncated);
    }
}

// ---------------------------------------------------------------------------
// Market discovery via Gamma API
// ---------------------------------------------------------------------------

async fn discover_btc_market() -> Result<(String, String, String), Box<dyn std::error::Error + Send + Sync>> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()?;

    // Search for active BTC 5-minute markets
    let url = "https://gamma-api.polymarket.com/markets?closed=false&limit=20&tag=crypto&order=volume&ascending=false";
    let resp = client.get(url).send().await?;
    let markets: Vec<GammaMarket> = resp.json().await?;

    // Try to find a BTC 5-min market
    for m in &markets {
        let q = m.question.to_lowercase();
        if (q.contains("btc") || q.contains("bitcoin")) && q.contains("5") && m.active {
            if let Some(token) = m.tokens.iter().find(|t| t.outcome == "Yes") {
                return Ok((m.condition_id.clone(), token.token_id.clone(), m.question.clone()));
            }
        }
    }

    // Fallback: return the first active crypto market with tokens
    for m in &markets {
        if m.active && !m.tokens.is_empty() {
            let token = &m.tokens[0];
            return Ok((m.condition_id.clone(), token.token_id.clone(), m.question.clone()));
        }
    }

    Err("No suitable BTC market found on Polymarket".into())
}

async fn lookup_token_by_condition(
    condition_id: &str,
) -> Result<(String, String), Box<dyn std::error::Error + Send + Sync>> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .build()?;

    let url = format!(
        "https://gamma-api.polymarket.com/markets?condition_id={}",
        condition_id
    );
    let resp = client.get(&url).send().await?;
    let markets: Vec<GammaMarket> = resp.json().await?;

    if let Some(m) = markets.first() {
        if let Some(token) = m.tokens.iter().find(|t| t.outcome == "Yes") {
            return Ok((token.token_id.clone(), m.question.clone()));
        }
        if let Some(token) = m.tokens.first() {
            return Ok((token.token_id.clone(), m.question.clone()));
        }
    }

    Err(format!("No tokens found for condition_id {}", condition_id).into())
}

// ---------------------------------------------------------------------------
// WebSocket connection loop
// ---------------------------------------------------------------------------

async fn ws_loop(state: Arc<Mutex<AppState>>, token_id: String) {
    let ws_url = "wss://ws-subscriptions-clob.polymarket.com/ws/market";
    let mut backoff_secs = 1u64;

    loop {
        {
            let mut s = state.lock().await;
            s.status_line = format!("Connecting to {}...", ws_url);
        }

        let connect_result = connect_async(ws_url).await;
        match connect_result {
            Ok((ws_stream, _response)) => {
                backoff_secs = 1; // reset on success
                let (mut write, mut read) = ws_stream.split();

                {
                    let mut s = state.lock().await;
                    s.connected = true;
                    s.status_line = "Connected. Subscribing...".to_string();
                }

                // Subscribe to the token
                let sub_msg = serde_json::json!({
                    "type": "market",
                    "assets_ids": [&token_id],
                });
                let sub_text = serde_json::to_string(&sub_msg).unwrap();

                if let Err(e) = write
                    .send(tungstenite::Message::Text(sub_text.clone().into()))
                    .await
                {
                    let mut s = state.lock().await;
                    s.status_line = format!("Subscribe failed: {}", e);
                    s.connected = false;
                    continue;
                }

                {
                    let mut s = state.lock().await;
                    s.status_line = format!("Subscribed to token {}", &token_id[..token_id.len().min(16)]);
                    s.push_raw_json(&format!(">>> SENT: {}", sub_text));
                }

                // Read loop
                while let Some(msg_result) = read.next().await {
                    match msg_result {
                        Ok(tungstenite::Message::Text(text)) => {
                            let text_str: &str = text.as_ref();
                            let mut s = state.lock().await;
                            s.push_raw_json(text_str);
                            process_ws_message(&mut s, text_str);
                        }
                        Ok(tungstenite::Message::Ping(payload)) => {
                            let _ = write
                                .send(tungstenite::Message::Pong(payload))
                                .await;
                        }
                        Ok(tungstenite::Message::Close(_)) => {
                            let mut s = state.lock().await;
                            s.status_line = "Server closed connection".to_string();
                            s.connected = false;
                            break;
                        }
                        Err(e) => {
                            let mut s = state.lock().await;
                            s.status_line = format!("WS error: {}", e);
                            s.connected = false;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Err(e) => {
                let mut s = state.lock().await;
                s.status_line = format!("Connection failed: {}", e);
                s.connected = false;
                s.reconnect_count += 1;
            }
        }

        // Exponential backoff (cap at 60s)
        {
            let mut s = state.lock().await;
            s.status_line = format!(
                "Reconnecting in {}s (attempt #{})...",
                backoff_secs,
                s.reconnect_count + 1
            );
        }
        tokio::time::sleep(Duration::from_secs(backoff_secs)).await;
        backoff_secs = (backoff_secs * 2).min(60);
    }
}

fn process_ws_message(state: &mut AppState, raw: &str) {
    // Try parsing as a JSON array (Polymarket often sends arrays of events)
    if let Ok(arr) = serde_json::from_str::<Vec<serde_json::Value>>(raw) {
        for item in &arr {
            process_single_event(state, item);
        }
        return;
    }

    // Try as a single object
    if let Ok(obj) = serde_json::from_str::<serde_json::Value>(raw) {
        process_single_event(state, &obj);
    }
}

fn process_single_event(state: &mut AppState, v: &serde_json::Value) {
    let event_type = v
        .get("event_type")
        .or_else(|| v.get("type"))
        .and_then(|t| t.as_str())
        .unwrap_or("");

    match event_type {
        "price_change" | "last_trade_price" | "tick_size_change" => {
            if let Some(price_str) = v.get("price").and_then(|p| p.as_str()) {
                if let Ok(price) = price_str.parse::<f64>() {
                    state.push_price(price);
                    state.status_line = format!(
                        "Live | Price: {:.4} | {}",
                        price,
                        Utc::now().format("%H:%M:%S")
                    );
                }
            }
        }
        "trade" | "last_trade" => {
            let price = v
                .get("price")
                .and_then(|p| p.as_str().and_then(|s| s.parse::<f64>().ok()))
                .unwrap_or(0.0);
            let size = v
                .get("size")
                .and_then(|p| p.as_str().and_then(|s| s.parse::<f64>().ok()))
                .unwrap_or(0.0);
            let side = v
                .get("side")
                .and_then(|s| s.as_str())
                .unwrap_or("?")
                .to_string();

            if price > 0.0 {
                state.push_trade(TradeTick {
                    price,
                    size,
                    side,
                    ts: Utc::now(),
                });
                state.status_line = format!(
                    "Live | Last trade: {:.4} x {:.2} | {}",
                    price,
                    size,
                    Utc::now().format("%H:%M:%S")
                );
            }
        }
        "book" | "order_book" => {
            let mut bids: Vec<(f64, f64)> = Vec::new();
            let mut asks: Vec<(f64, f64)> = Vec::new();

            if let Some(b_arr) = v.get("bids").and_then(|b| b.as_array()) {
                for b in b_arr {
                    let price = b
                        .get("price")
                        .and_then(|p| p.as_str().and_then(|s| s.parse().ok()))
                        .unwrap_or(0.0);
                    let size = b
                        .get("size")
                        .and_then(|p| p.as_str().and_then(|s| s.parse().ok()))
                        .unwrap_or(0.0);
                    if price > 0.0 {
                        bids.push((price, size));
                    }
                }
            }
            if let Some(a_arr) = v.get("asks").and_then(|a| a.as_array()) {
                for a in a_arr {
                    let price = a
                        .get("price")
                        .and_then(|p| p.as_str().and_then(|s| s.parse().ok()))
                        .unwrap_or(0.0);
                    let size = a
                        .get("size")
                        .and_then(|p| p.as_str().and_then(|s| s.parse().ok()))
                        .unwrap_or(0.0);
                    if price > 0.0 {
                        asks.push((price, size));
                    }
                }
            }

            // Sort bids descending, asks ascending
            bids.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
            asks.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());

            state.update_book(bids, asks);
        }
        _ => {
            // Check if there's price data at the top level regardless of type
            if let Some(price_str) = v.get("price").and_then(|p| p.as_str()) {
                if let Ok(price) = price_str.parse::<f64>() {
                    if price > 0.0 && price <= 1.0 {
                        state.push_price(price);
                    }
                }
            }
            // Check for embedded changes array (some Polymarket formats)
            if let Some(changes) = v.get("changes").and_then(|c| c.as_array()) {
                for change in changes {
                    if let Some(arr) = change.as_array() {
                        // Format: ["price", "size"] or similar
                        if arr.len() >= 2 {
                            if let (Some(p), Some(_s)) = (
                                arr[0].as_str().and_then(|x| x.parse::<f64>().ok()),
                                arr[1].as_str().and_then(|x| x.parse::<f64>().ok()),
                            ) {
                                if p > 0.0 && p <= 1.0 {
                                    state.push_price(p);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// RTDS (Real-Time Data Socket) — crypto_prices, chainlink, activity feeds
// wss://ws-live-data.polymarket.com
// ---------------------------------------------------------------------------

async fn rtds_loop(state: Arc<Mutex<AppState>>, event_slug: Option<String>) {
    let ws_url = "wss://ws-live-data.polymarket.com";
    let mut backoff_secs = 1u64;

    loop {
        {
            let mut s = state.lock().await;
            s.rtds_status = format!("RTDS: connecting to {}...", ws_url);
        }

        let connect_result = connect_async(ws_url).await;
        match connect_result {
            Ok((ws_stream, _response)) => {
                backoff_secs = 1;
                let (mut write, mut read) = ws_stream.split();

                {
                    let mut s = state.lock().await;
                    s.rtds_connected = true;
                    s.rtds_status = "RTDS: connected, subscribing...".to_string();
                }

                // Build subscriptions: crypto_prices + chainlink + activity trades
                let mut subs = vec![
                    serde_json::json!({
                        "topic": "crypto_prices",
                        "type": "update",
                        "filters": "{\"symbol\":\"BTCUSDT\"}"
                    }),
                    serde_json::json!({
                        "topic": "crypto_prices_chainlink",
                        "type": "update",
                        "filters": "{\"symbol\":\"BTCUSDT\"}"
                    }),
                ];

                if let Some(ref slug) = event_slug {
                    subs.push(serde_json::json!({
                        "topic": "activity",
                        "type": "trades",
                        "filters": format!("{{\"event_slug\":\"{}\"}}", slug)
                    }));
                }

                let sub_msg = serde_json::json!({ "subscriptions": subs });
                let sub_text = serde_json::to_string(&sub_msg).unwrap();

                if let Err(e) = write
                    .send(tungstenite::Message::Text(sub_text.clone().into()))
                    .await
                {
                    let mut s = state.lock().await;
                    s.rtds_status = format!("RTDS subscribe failed: {}", e);
                    s.rtds_connected = false;
                    continue;
                }

                {
                    let mut s = state.lock().await;
                    s.rtds_status = "RTDS: live (BTC + Chainlink + Trades)".to_string();
                    s.push_raw_json(&format!(">>> RTDS SENT: {}", &sub_text[..sub_text.len().min(200)]));
                }

                // Read loop
                while let Some(msg_result) = read.next().await {
                    match msg_result {
                        Ok(tungstenite::Message::Text(text)) => {
                            let text_str: &str = text.as_ref();
                            let mut s = state.lock().await;
                            process_rtds_message(&mut s, text_str);
                        }
                        Ok(tungstenite::Message::Ping(payload)) => {
                            let _ = write
                                .send(tungstenite::Message::Pong(payload))
                                .await;
                        }
                        Ok(tungstenite::Message::Close(_)) => {
                            let mut s = state.lock().await;
                            s.rtds_status = "RTDS: server closed".to_string();
                            s.rtds_connected = false;
                            break;
                        }
                        Err(e) => {
                            let mut s = state.lock().await;
                            s.rtds_status = format!("RTDS error: {}", e);
                            s.rtds_connected = false;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Err(e) => {
                let mut s = state.lock().await;
                s.rtds_status = format!("RTDS connection failed: {}", e);
                s.rtds_connected = false;
            }
        }

        // Exponential backoff (cap at 60s)
        {
            let mut s = state.lock().await;
            s.rtds_status = format!("RTDS: reconnecting in {}s...", backoff_secs);
        }
        tokio::time::sleep(Duration::from_secs(backoff_secs)).await;
        backoff_secs = (backoff_secs * 2).min(60);
    }
}

fn process_rtds_message(state: &mut AppState, raw: &str) {
    let v: serde_json::Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(_) => return,
    };

    let topic = v.get("topic").and_then(|t| t.as_str()).unwrap_or("");
    let msg_type = v.get("type").and_then(|t| t.as_str()).unwrap_or("");

    match topic {
        "crypto_prices" => {
            if let Some(payload) = v.get("payload") {
                if let Some(value) = payload.get("value").and_then(|v| v.as_f64()) {
                    state.push_btc_ref_price(value);
                    state.rtds_status = format!(
                        "RTDS: BTC ${:.2} | CL ${:.2} | {}",
                        value,
                        state.btc_chainlink_price,
                        Utc::now().format("%H:%M:%S")
                    );
                }
                // Handle initial historical dump (array of data points)
                if let Some(data) = payload.get("data").and_then(|d| d.as_array()) {
                    for point in data {
                        if let Some(value) = point.get("value").and_then(|v| v.as_f64()) {
                            state.push_btc_ref_price(value);
                        }
                    }
                }
            }
        }
        "crypto_prices_chainlink" => {
            if let Some(payload) = v.get("payload") {
                if let Some(value) = payload.get("value").and_then(|v| v.as_f64()) {
                    state.btc_chainlink_price = value;
                    state.rtds_status = format!(
                        "RTDS: BTC ${:.2} | CL ${:.2} | {}",
                        state.btc_ref_price,
                        value,
                        Utc::now().format("%H:%M:%S")
                    );
                }
            }
        }
        "activity" if msg_type == "trades" || msg_type == "orders_matched" => {
            if let Some(payload) = v.get("payload") {
                let price = payload
                    .get("price")
                    .and_then(|p| p.as_f64().or_else(|| p.as_str().and_then(|s| s.parse().ok())))
                    .unwrap_or(0.0);
                let size = payload
                    .get("size")
                    .and_then(|p| p.as_f64().or_else(|| p.as_str().and_then(|s| s.parse().ok())))
                    .unwrap_or(0.0);
                let side = payload
                    .get("side")
                    .and_then(|s| s.as_str())
                    .unwrap_or("?")
                    .to_string();

                if price > 0.0 {
                    state.push_trade(TradeTick {
                        price,
                        size,
                        side: side.clone(),
                        ts: Utc::now(),
                    });
                    state.push_raw_json(&format!(
                        "{{\"rtds_trade\":\"{} {:.4} x {:.2}\"}}",
                        side, price, size
                    ));
                }
            }
        }
        _ => {
            // Handle subscription handler initial data dump for crypto prices
            if let Some(symbol) = v.get("symbol").and_then(|s| s.as_str()) {
                if symbol == "BTCUSDT" {
                    if let Some(data) = v.get("data").and_then(|d| d.as_array()) {
                        for point in data {
                            if let Some(value) = point.get("value").and_then(|v| v.as_f64()) {
                                state.push_btc_ref_price(value);
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Binance WebSocket — fastest BTC/USD price feed
// wss://stream.binance.com:9443/ws/btcusdt@trade
// ---------------------------------------------------------------------------

async fn binance_ws_loop(state: Arc<Mutex<AppState>>) {
    let ws_url = "wss://stream.binance.com:9443/ws/btcusdt@trade";
    let mut backoff_secs = 1u64;

    loop {
        {
            let mut s = state.lock().await;
            s.binance_status = "Binance: connecting...".to_string();
        }

        let connect_result = connect_async(ws_url).await;
        match connect_result {
            Ok((ws_stream, _response)) => {
                backoff_secs = 1;
                let (mut write, mut read) = ws_stream.split();

                {
                    let mut s = state.lock().await;
                    s.binance_connected = true;
                    s.binance_status = "Binance: live".to_string();
                }

                while let Some(msg_result) = read.next().await {
                    match msg_result {
                        Ok(tungstenite::Message::Text(text)) => {
                            let text_str: &str = text.as_ref();
                            if let Ok(v) = serde_json::from_str::<serde_json::Value>(text_str) {
                                // Binance trade format: {"p": "97234.50", ...}
                                if let Some(price_str) = v.get("p").and_then(|p| p.as_str()) {
                                    if let Ok(price) = price_str.parse::<f64>() {
                                        let mut s = state.lock().await;
                                        s.push_binance_price(price);
                                        s.binance_status = format!(
                                            "Binance: ${:.2} | {}",
                                            price,
                                            Utc::now().format("%H:%M:%S.%3f")
                                        );
                                    }
                                }
                            }
                        }
                        Ok(tungstenite::Message::Ping(payload)) => {
                            let _ = write
                                .send(tungstenite::Message::Pong(payload))
                                .await;
                        }
                        Ok(tungstenite::Message::Close(_)) => {
                            let mut s = state.lock().await;
                            s.binance_status = "Binance: disconnected".to_string();
                            s.binance_connected = false;
                            break;
                        }
                        Err(e) => {
                            let mut s = state.lock().await;
                            s.binance_status = format!("Binance err: {}", e);
                            s.binance_connected = false;
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Err(e) => {
                let mut s = state.lock().await;
                s.binance_status = format!("Binance failed: {}", e);
                s.binance_connected = false;
            }
        }

        {
            let mut s = state.lock().await;
            s.binance_status = format!("Binance: reconnecting in {}s...", backoff_secs);
        }
        tokio::time::sleep(Duration::from_secs(backoff_secs)).await;
        backoff_secs = (backoff_secs * 2).min(60);
    }
}

// ---------------------------------------------------------------------------
// LLM analysis loop — queries local Ollama on an interval
// ---------------------------------------------------------------------------

async fn llm_loop(state: Arc<Mutex<AppState>>, model: String, ollama_url: String, interval_secs: u64) {
    let mut client = LlmClient::new(Some(model), Some(ollama_url));

    // Wait a few seconds for market data to arrive before first analysis
    tokio::time::sleep(Duration::from_secs(10)).await;

    // Health check
    {
        let is_healthy = client.health_check().await;
        let mut s = state.lock().await;
        s.llm_connected = client.connected;
        s.llm_status = client.status.clone();
        if !is_healthy {
            s.llm_history.push_back(format!("WARN: {}", client.status));
        }
    }

    loop {
        // Wait for enough market data
        let has_data = {
            let s = state.lock().await;
            s.last_price > 0.0
        };

        if has_data && client.connected {
            // Take snapshot
            let snapshot = {
                let s = state.lock().await;
                s.snapshot()
            };

            // Run analysis (this blocks until Ollama responds)
            let analysis = client.analyze(&snapshot).await;

            // Update state with results
            {
                let mut s = state.lock().await;
                let signal_line = format!(
                    "{} {} [{}] {}ms - {}",
                    Utc::now().format("%H:%M:%S"),
                    analysis.signal,
                    analysis.confidence,
                    analysis.latency_ms,
                    analysis.reasoning,
                );
                if s.llm_history.len() >= 10 {
                    s.llm_history.pop_front();
                }
                s.llm_history.push_back(signal_line);
                s.llm_analysis = analysis;
                s.llm_connected = client.connected;
                s.llm_status = client.status.clone();

                // Push to raw JSON feed for AI agents
                let llm_json = format!(
                    "{{\"llm_signal\":\"{}\",\"confidence\":\"{}\",\"reason\":\"{}\"}}",
                    s.llm_analysis.signal,
                    s.llm_analysis.confidence,
                    s.llm_analysis.reasoning.replace('"', "'"),
                );
                s.push_raw_json(&llm_json);
            }
        } else if !client.connected {
            // Retry health check
            client.health_check().await;
            let mut s = state.lock().await;
            s.llm_connected = client.connected;
            s.llm_status = client.status.clone();
        }

        tokio::time::sleep(Duration::from_secs(interval_secs)).await;
    }
}

// ---------------------------------------------------------------------------
// TUI rendering
// ---------------------------------------------------------------------------

fn draw_ui(f: &mut ratatui::Frame, state: &AppState) {
    let size = f.area();

    // Main vertical layout: top (55%) | AI panel (20%) | raw feed (25%)
    let main_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage(50),
            Constraint::Percentage(25),
            Constraint::Percentage(25),
        ])
        .split(size);

    // Top panel: left (price + chart) | right (book + tape)
    let top_chunks = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(main_chunks[0]);

    // Left top: price header + sparkline
    let left_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(9),  // Price header (expanded for all feeds + edge)
            Constraint::Min(5),    // Sparkline chart
        ])
        .split(top_chunks[0]);

    // Right top: order book + trade tape
    let right_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(55), Constraint::Percentage(45)])
        .split(top_chunks[1]);

    draw_price_header(f, left_chunks[0], state);
    draw_sparkline(f, left_chunks[1], state);
    draw_order_book(f, right_chunks[0], state);
    draw_trade_tape(f, right_chunks[1], state);
    draw_llm_panel(f, main_chunks[1], state);
    draw_raw_feed(f, main_chunks[2], state);
}

fn draw_price_header(f: &mut ratatui::Frame, area: Rect, state: &AppState) {
    let price = state.last_price;
    let change_pct = if state.price_5min_ago > 0.0 {
        ((price - state.price_5min_ago) / state.price_5min_ago) * 100.0
    } else {
        0.0
    };

    let change_color = if change_pct > 0.0 {
        Color::Green
    } else if change_pct < 0.0 {
        Color::Red
    } else {
        Color::White
    };

    let spread = if state.best_ask > state.best_bid {
        state.best_ask - state.best_bid
    } else {
        0.0
    };

    let conn_indicator = if state.connected {
        Span::styled("● LIVE", Style::default().fg(Color::Green).add_modifier(Modifier::BOLD))
    } else {
        Span::styled("○ DISCONNECTED", Style::default().fg(Color::Red).add_modifier(Modifier::BOLD))
    };

    let title = format!(" CLAW | {} ", &state.market_question[..state.market_question.len().min(50)]);

    let rtds_indicator = if state.rtds_connected {
        Span::styled("● RTDS", Style::default().fg(Color::Green))
    } else {
        Span::styled("○ RTDS", Style::default().fg(Color::DarkGray))
    };

    let binance_indicator = if state.binance_connected {
        Span::styled("● BIN", Style::default().fg(Color::Green))
    } else {
        Span::styled("○ BIN", Style::default().fg(Color::DarkGray))
    };

    let llm_indicator = if state.llm_connected {
        Span::styled("● LLM", Style::default().fg(Color::Green))
    } else {
        Span::styled("○ LLM", Style::default().fg(Color::DarkGray))
    };

    // Edge signal line
    let edge_line = if state.edge_signal.edge_active {
        let edge_color = if state.edge_signal.edge_strength > 0.6 {
            Color::Red
        } else if state.edge_signal.edge_strength > 0.3 {
            Color::Yellow
        } else {
            Color::Green
        };
        Line::from(vec![
            Span::styled(
                format!(" EDGE {} ", state.edge_signal.edge_direction),
                Style::default()
                    .fg(Color::Black)
                    .bg(edge_color)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!(
                    " Binance vs RTDS: {:+.4}%  str: {:.0}%",
                    state.edge_signal.binance_vs_rtds_delta_pct,
                    state.edge_signal.edge_strength * 100.0,
                ),
                Style::default().fg(edge_color).add_modifier(Modifier::BOLD),
            ),
        ])
    } else {
        Line::from(vec![Span::styled(
            format!(
                " edge: {:+.4}% (inactive)",
                state.edge_signal.binance_vs_rtds_delta_pct
            ),
            Style::default().fg(Color::DarkGray),
        )])
    };

    let lines = vec![
        Line::from(vec![
            Span::styled(
                format!(" Price: {:.4}  ", price),
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("5m: {:+.2}%  ", change_pct),
                Style::default()
                    .fg(change_color)
                    .add_modifier(Modifier::BOLD),
            ),
            conn_indicator,
            Span::raw(" "),
            rtds_indicator,
            Span::raw(" "),
            binance_indicator,
            Span::raw(" "),
            llm_indicator,
        ]),
        Line::from(vec![
            Span::styled(
                format!(" Bid: {:.4}", state.best_bid),
                Style::default().fg(Color::Green),
            ),
            Span::raw("  "),
            Span::styled(
                format!("Ask: {:.4}", state.best_ask),
                Style::default().fg(Color::Red),
            ),
            Span::raw("  "),
            Span::styled(
                format!("Spread: {:.4}", spread),
                Style::default().fg(Color::Yellow),
            ),
        ]),
        Line::from(vec![
            Span::styled(
                format!(" Binance: ${:.2}", state.binance_btc_price),
                Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
            ),
            Span::raw("  "),
            Span::styled(
                format!("RTDS: ${:.2}", state.btc_ref_price),
                Style::default().fg(Color::Cyan),
            ),
            Span::raw("  "),
            Span::styled(
                format!("CL: ${:.2}", state.btc_chainlink_price),
                Style::default().fg(Color::Magenta),
            ),
        ]),
        edge_line,
        Line::from(vec![Span::styled(
            format!(" {} | {}", state.status_line, state.binance_status),
            Style::default().fg(Color::DarkGray),
        )]),
    ];

    let block = Block::default()
        .borders(Borders::ALL)
        .title(title)
        .border_style(Style::default().fg(Color::Cyan));

    let paragraph = Paragraph::new(lines).block(block);
    f.render_widget(paragraph, area);
}

fn draw_sparkline(f: &mut ratatui::Frame, area: Rect, state: &AppState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Price Chart (ASCII) ")
        .border_style(Style::default().fg(Color::Cyan));

    let inner = block.inner(area);
    f.render_widget(block, area);

    if state.sparkline.is_empty() || inner.width < 4 || inner.height < 2 {
        let msg = Paragraph::new(" Waiting for price data...");
        f.render_widget(msg, inner);
        return;
    }

    let width = inner.width as usize;
    let _height = inner.height as usize;

    // Get the last `width` data points
    let data: Vec<f64> = state
        .sparkline
        .iter()
        .rev()
        .take(width)
        .copied()
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    let min_val = data.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_val = data.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let range = if (max_val - min_val).abs() < 1e-10 {
        1.0
    } else {
        max_val - min_val
    };

    // ASCII braille-like sparkline using block characters
    let spark_chars = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

    let mut chart_lines: Vec<Line> = Vec::new();

    // Simple single-row sparkline
    let mut spans: Vec<Span> = Vec::new();
    for &val in &data {
        let normalized = ((val - min_val) / range * 7.0).round() as usize;
        let idx = normalized.min(7);
        let color = if val >= state.price_5min_ago {
            Color::Green
        } else {
            Color::Red
        };
        spans.push(Span::styled(
            spark_chars[idx].to_string(),
            Style::default().fg(color),
        ));
    }
    chart_lines.push(Line::from(spans));

    // Price axis labels
    chart_lines.push(Line::from(vec![
        Span::styled(
            format!("L:{:.4}", min_val),
            Style::default().fg(Color::DarkGray),
        ),
        Span::raw(" "),
        Span::styled(
            format!("H:{:.4}", max_val),
            Style::default().fg(Color::DarkGray),
        ),
        Span::raw("  "),
        Span::styled(
            format!("pts:{}", data.len()),
            Style::default().fg(Color::DarkGray),
        ),
    ]));

    let paragraph = Paragraph::new(chart_lines);
    f.render_widget(paragraph, inner);
}

fn draw_order_book(f: &mut ratatui::Frame, area: Rect, state: &AppState) {
    let imbalance_style = if state.book.imbalance_alert {
        Style::default()
            .fg(Color::Black)
            .bg(Color::Yellow)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(Color::DarkGray)
    };

    let imb_title = format!(
        " Order Book | Imb: {:.0}% {} ",
        state.book.imbalance_ratio * 100.0,
        state.book.imbalance_direction
    );

    let block = Block::default()
        .borders(Borders::ALL)
        .title(Span::styled(imb_title, imbalance_style))
        .border_style(if state.book.imbalance_alert {
            Style::default().fg(Color::Yellow)
        } else {
            Style::default().fg(Color::Cyan)
        });

    let inner = block.inner(area);
    f.render_widget(block, area);

    if state.book.bids.is_empty() && state.book.asks.is_empty() {
        let msg = Paragraph::new(" Waiting for order book...");
        f.render_widget(msg, inner);
        return;
    }

    let max_size: f64 = state
        .book
        .bids
        .iter()
        .chain(state.book.asks.iter())
        .map(|(_, s)| *s)
        .fold(0.0, f64::max);

    let bar_width = inner.width.saturating_sub(20) as usize;
    let half_height = inner.height as usize / 2;

    let mut lines: Vec<Line> = Vec::new();

    // Asks (top, reversed so best ask is near the middle)
    let asks_to_show: Vec<_> = state.book.asks.iter().take(half_height).collect();
    for (price, size) in asks_to_show.iter().rev() {
        let bar_len = if max_size > 0.0 {
            ((size / max_size) * bar_width as f64).round() as usize
        } else {
            0
        };
        let bar: String = "█".repeat(bar_len.min(bar_width));
        lines.push(Line::from(vec![
            Span::styled(
                format!("{:>8.4} {:>8.2} ", price, size),
                Style::default().fg(Color::Red),
            ),
            Span::styled(bar, Style::default().fg(Color::Red)),
        ]));
    }

    // Separator
    lines.push(Line::from(vec![Span::styled(
        format!(
            "--- spread: {:.4} ---",
            (state.best_ask - state.best_bid).max(0.0)
        ),
        Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::DIM),
    )]));

    // Bids (bottom)
    for (price, size) in state.book.bids.iter().take(half_height) {
        let bar_len = if max_size > 0.0 {
            ((size / max_size) * bar_width as f64).round() as usize
        } else {
            0
        };
        let bar: String = "█".repeat(bar_len.min(bar_width));
        lines.push(Line::from(vec![
            Span::styled(
                format!("{:>8.4} {:>8.2} ", price, size),
                Style::default().fg(Color::Green),
            ),
            Span::styled(bar, Style::default().fg(Color::Green)),
        ]));
    }

    let paragraph = Paragraph::new(lines);
    f.render_widget(paragraph, inner);
}

fn draw_trade_tape(f: &mut ratatui::Frame, area: Rect, state: &AppState) {
    let block = Block::default()
        .borders(Borders::ALL)
        .title(" Trade Tape ")
        .border_style(Style::default().fg(Color::Cyan));

    let inner = block.inner(area);
    f.render_widget(block, area);

    let max_lines = inner.height as usize;
    let trades: Vec<&TradeTick> = state.trades.iter().rev().take(max_lines).collect();

    let mut lines: Vec<Line> = Vec::new();
    for t in trades.iter().rev() {
        let side_color = if t.side.to_uppercase() == "BUY" {
            Color::Green
        } else if t.side.to_uppercase() == "SELL" {
            Color::Red
        } else {
            Color::White
        };

        lines.push(Line::from(vec![
            Span::styled(
                format!("{} ", t.ts.format("%H:%M:%S")),
                Style::default().fg(Color::DarkGray),
            ),
            Span::styled(
                format!("{:>4} ", t.side.to_uppercase()),
                Style::default().fg(side_color).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{:.4} x {:.2}", t.price, t.size),
                Style::default().fg(Color::White),
            ),
        ]));
    }

    if lines.is_empty() {
        lines.push(Line::from(" Waiting for trades..."));
    }

    let paragraph = Paragraph::new(lines);
    f.render_widget(paragraph, inner);
}

fn draw_llm_panel(f: &mut ratatui::Frame, area: Rect, state: &AppState) {
    let analysis = &state.llm_analysis;

    // Signal badge color
    let (signal_color, signal_bg) = match analysis.signal.as_str() {
        "LONG" => (Color::Black, Color::Green),
        "SHORT" => (Color::Black, Color::Red),
        _ => (Color::Black, Color::DarkGray),
    };

    let confidence_color = match analysis.confidence.as_str() {
        "HIGH" => Color::Green,
        "MEDIUM" => Color::Yellow,
        _ => Color::DarkGray,
    };

    let age_secs = analysis.timestamp.elapsed().as_secs();
    let age_str = if age_secs < 60 {
        format!("{}s ago", age_secs)
    } else {
        format!("{}m ago", age_secs / 60)
    };

    let title = format!(
        " AI Signal [Qwen 2.5 Coder] | {} ",
        state.llm_status
    );

    let block = Block::default()
        .borders(Borders::ALL)
        .title(Span::styled(
            title,
            if state.llm_connected {
                Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD)
            } else {
                Style::default().fg(Color::DarkGray)
            },
        ))
        .border_style(if state.llm_connected {
            Style::default().fg(Color::Magenta)
        } else {
            Style::default().fg(Color::DarkGray)
        });

    let inner = block.inner(area);
    f.render_widget(block, area);

    let mut lines: Vec<Line> = Vec::new();

    // Current signal line
    lines.push(Line::from(vec![
        Span::styled(
            format!(" {} ", analysis.signal),
            Style::default()
                .fg(signal_color)
                .bg(signal_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            format!("Confidence: {}", analysis.confidence),
            Style::default().fg(confidence_color).add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
        Span::styled(
            format!("{}ms  {}", analysis.latency_ms, age_str),
            Style::default().fg(Color::DarkGray),
        ),
    ]));

    // Reasoning
    lines.push(Line::from(vec![
        Span::styled(
            format!(" {}", analysis.reasoning),
            Style::default().fg(Color::White),
        ),
    ]));

    // Separator
    lines.push(Line::from(Span::styled(
        " ─── history ───",
        Style::default().fg(Color::DarkGray),
    )));

    // Signal history
    let max_history = inner.height.saturating_sub(4) as usize;
    for entry in state.llm_history.iter().rev().take(max_history) {
        let color = if entry.contains("LONG") {
            Color::Green
        } else if entry.contains("SHORT") {
            Color::Red
        } else if entry.contains("WARN") {
            Color::Yellow
        } else {
            Color::DarkGray
        };
        lines.push(Line::from(Span::styled(
            format!(" {}", entry),
            Style::default().fg(color),
        )));
    }

    if state.llm_history.is_empty() && !state.llm_connected {
        lines.push(Line::from(Span::styled(
            " Ollama not detected. Run: ollama serve && ollama pull qwen2.5-coder:14b",
            Style::default().fg(Color::Yellow),
        )));
    }

    let paragraph = Paragraph::new(lines).wrap(Wrap { trim: true });
    f.render_widget(paragraph, inner);
}

fn draw_raw_feed(f: &mut ratatui::Frame, area: Rect, state: &AppState) {
    let imbalance_json = if state.book.imbalance_alert {
        format!(
            " | M.A.S. ALERT: {} ({:.0}%)",
            state.book.imbalance_direction,
            state.book.imbalance_ratio * 100.0
        )
    } else {
        String::new()
    };

    let title = format!(" Raw JSON Feed (AI Agent){} ", imbalance_json);

    let alert_style = if state.book.imbalance_alert {
        Style::default().fg(Color::Yellow).add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(Color::Cyan)
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .title(Span::styled(title, alert_style))
        .border_style(Style::default().fg(Color::DarkGray));

    let max_lines = area.height.saturating_sub(2) as usize;
    let lines: Vec<Line> = state
        .raw_json
        .iter()
        .rev()
        .take(max_lines)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .map(|s| {
            // Color-code JSON keys
            let color = if s.contains("\"price\"") || s.contains("price_change") {
                Color::Yellow
            } else if s.contains("\"trade\"") || s.contains("\"last_trade\"") {
                Color::Magenta
            } else if s.contains("\"book\"") || s.contains("\"bids\"") {
                Color::Blue
            } else if s.starts_with(">>>") {
                Color::Cyan
            } else {
                Color::DarkGray
            };
            Line::from(Span::styled(s.clone(), Style::default().fg(color)))
        })
        .collect();

    // Append M.A.S. structured output for AI consumption
    let mut all_lines = lines;
    if state.book.imbalance_alert {
        all_lines.push(Line::from(Span::styled(
            format!(
                "{{\"mas_alert\":true,\"direction\":\"{}\",\"imbalance_pct\":{:.1},\"bid_levels\":{},\"ask_levels\":{},\"best_bid\":{:.4},\"best_ask\":{:.4},\"spread\":{:.4}}}",
                state.book.imbalance_direction,
                state.book.imbalance_ratio * 100.0,
                state.book.bids.len(),
                state.book.asks.len(),
                state.best_bid,
                state.best_ask,
                (state.best_ask - state.best_bid).max(0.0),
            ),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )));
    }

    let paragraph = Paragraph::new(all_lines).block(block).wrap(Wrap { trim: true });
    f.render_widget(paragraph, area);
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let cli = Cli::parse();

    // Resolve token ID
    let (token_id, question) = if let Some(tid) = cli.token_id {
        (tid.clone(), format!("Token: {}...", &tid[..tid.len().min(16)]))
    } else if let Some(cid) = cli.condition_id {
        eprintln!("Looking up condition_id: {}...", cid);
        match lookup_token_by_condition(&cid).await {
            Ok((tid, q)) => (tid, q),
            Err(e) => {
                eprintln!("Failed to lookup condition_id: {}", e);
                eprintln!("Falling back to auto-discovery...");
                match discover_btc_market().await {
                    Ok((_cid, tid, q)) => (tid, q),
                    Err(e2) => {
                        eprintln!("Auto-discovery also failed: {}", e2);
                        return Err(e2);
                    }
                }
            }
        }
    } else {
        eprintln!("No condition_id or token_id specified. Auto-discovering BTC 5-min market...");
        match discover_btc_market().await {
            Ok((_cid, tid, q)) => (tid, q),
            Err(e) => {
                eprintln!("Auto-discovery failed: {}", e);
                eprintln!("Provide --condition-id or --token-id, or set POLYMARKET_CONDITION_ID / POLYMARKET_TOKEN_ID env vars.");
                return Err(e);
            }
        }
    };

    eprintln!("Market: {}", question);
    eprintln!("Token ID: {}", token_id);

    if cli.backtest_api_key.is_some() {
        eprintln!("Backtest API key loaded (POLYBACKTEST_API_KEY)");
    }

    let headless = cli.headless;
    let event_slug = cli.event_slug.clone();

    let state = Arc::new(Mutex::new(AppState::new(
        question,
        token_id.clone(),
        cli.backtest_api_key,
    )));

    // Spawn CLOB WebSocket task
    let ws_state = state.clone();
    let ws_token = token_id.clone();
    tokio::spawn(async move {
        ws_loop(ws_state, ws_token).await;
    });

    // Spawn RTDS WebSocket task (crypto_prices, chainlink, activity)
    let rtds_state = state.clone();
    tokio::spawn(async move {
        rtds_loop(rtds_state, event_slug).await;
    });

    // Spawn Binance WebSocket task (fastest BTC price for edge detection)
    let binance_state = state.clone();
    tokio::spawn(async move {
        binance_ws_loop(binance_state).await;
    });

    // Spawn LLM analysis loop (local Ollama)
    if !cli.no_llm {
        let llm_state = state.clone();
        let llm_model = cli.llm_model.clone();
        let ollama_url = cli.ollama_url.clone();
        let llm_interval = cli.llm_interval;
        eprintln!("LLM: {} @ {} (every {}s)", llm_model, ollama_url, llm_interval);
        tokio::spawn(async move {
            llm_loop(llm_state, llm_model, ollama_url, llm_interval).await;
        });
    } else {
        eprintln!("LLM: disabled (--no-llm)");
    }

    if headless {
        // Headless mode: output JSON snapshots to stdout (for Railway / server deploy)
        eprintln!("Running in headless mode (JSON output to stdout)");
        let tick_duration = Duration::from_millis(cli.tick_ms.max(500));
        loop {
            tokio::time::sleep(tick_duration).await;
            let s = state.lock().await;
            let snapshot = serde_json::json!({
                "ts": Utc::now().to_rfc3339(),
                "market": s.market_question,
                "price": s.last_price,
                "price_5m_ago": s.price_5min_ago,
                "best_bid": s.best_bid,
                "best_ask": s.best_ask,
                "spread": (s.best_ask - s.best_bid).max(0.0),
                "binance_btc": s.binance_btc_price,
                "rtds_btc": s.btc_ref_price,
                "chainlink_btc": s.btc_chainlink_price,
                "edge": {
                    "active": s.edge_signal.edge_active,
                    "direction": s.edge_signal.edge_direction,
                    "delta_pct": s.edge_signal.binance_vs_rtds_delta_pct,
                    "strength": s.edge_signal.edge_strength,
                },
                "book_imbalance": {
                    "ratio": s.book.imbalance_ratio,
                    "alert": s.book.imbalance_alert,
                    "direction": s.book.imbalance_direction,
                },
                "llm": {
                    "signal": s.llm_analysis.signal,
                    "confidence": s.llm_analysis.confidence,
                    "reasoning": s.llm_analysis.reasoning,
                    "latency_ms": s.llm_analysis.latency_ms,
                },
                "feeds": {
                    "clob": s.connected,
                    "rtds": s.rtds_connected,
                    "binance": s.binance_connected,
                    "llm": s.llm_connected,
                },
                "trades_count": s.trades.len(),
                "last_trade": s.trades.back().map(|t| serde_json::json!({
                    "price": t.price,
                    "size": t.size,
                    "side": t.side,
                })),
            });
            drop(s);
            println!("{}", snapshot);
        }
    }

    // TUI mode
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    let tick_duration = Duration::from_millis(cli.tick_ms);

    loop {
        // Draw
        {
            let s = state.lock().await;
            terminal.draw(|f| draw_ui(f, &s))?;
        }

        // Handle input
        if event::poll(tick_duration)? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Char('Q') => break,
                        KeyCode::Esc => break,
                        KeyCode::Char('c') if key.modifiers.contains(crossterm::event::KeyModifiers::CONTROL) => break,
                        _ => {}
                    }
                }
            }
        }
    }

    // Cleanup
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    eprintln!("CLAW terminal shut down cleanly.");
    Ok(())
}
