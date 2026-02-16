use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Ollama API types
// ---------------------------------------------------------------------------

#[derive(Serialize)]
struct OllamaRequest {
    model: String,
    prompt: String,
    stream: bool,
    options: OllamaOptions,
}

#[derive(Serialize)]
struct OllamaOptions {
    temperature: f32,
    num_predict: u32,
    top_p: f32,
}

#[derive(Deserialize)]
struct OllamaResponse {
    response: String,
}

// ---------------------------------------------------------------------------
// Market snapshot fed to the LLM
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct MarketSnapshot {
    pub market_question: String,
    pub price: f64,
    pub price_5m_ago: f64,
    pub change_pct: f64,
    pub best_bid: f64,
    pub best_ask: f64,
    pub spread: f64,
    pub book_imbalance_pct: f64,
    pub book_direction: String,
    pub book_alert: bool,
    pub binance_btc: f64,
    pub rtds_btc: f64,
    pub chainlink_btc: f64,
    pub edge_active: bool,
    pub edge_direction: String,
    pub edge_delta_pct: f64,
    pub edge_strength: f64,
    pub recent_trades_buy: usize,
    pub recent_trades_sell: usize,
    pub total_trade_count: usize,
}

// ---------------------------------------------------------------------------
// LLM analysis result
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct LlmAnalysis {
    pub signal: String,       // "LONG", "SHORT", "HOLD", "WAIT"
    pub confidence: String,   // "HIGH", "MEDIUM", "LOW"
    pub reasoning: String,    // 1-2 sentence explanation
    pub raw_response: String, // full LLM output
    pub timestamp: Instant,
    pub latency_ms: u128,
}

impl Default for LlmAnalysis {
    fn default() -> Self {
        Self {
            signal: "WAIT".to_string(),
            confidence: "LOW".to_string(),
            reasoning: "Waiting for first analysis...".to_string(),
            raw_response: String::new(),
            timestamp: Instant::now(),
            latency_ms: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// LLM Client
// ---------------------------------------------------------------------------

pub struct LlmClient {
    client: Client,
    base_url: String,
    model: String,
    pub last_analysis: LlmAnalysis,
    pub connected: bool,
    pub status: String,
    pub analysis_count: u32,
}

impl LlmClient {
    pub fn new(model: Option<String>, ollama_url: Option<String>) -> Self {
        Self {
            client: Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .expect("Failed to build HTTP client"),
            base_url: ollama_url.unwrap_or_else(|| "http://localhost:11434".to_string()),
            model: model.unwrap_or_else(|| "qwen2.5-coder:14b".to_string()),
            last_analysis: LlmAnalysis::default(),
            connected: false,
            status: "LLM: waiting...".to_string(),
            analysis_count: 0,
        }
    }

    /// Check if Ollama is reachable and the model is available
    pub async fn health_check(&mut self) -> bool {
        let url = format!("{}/api/tags", self.base_url);
        match self.client.get(&url).send().await {
            Ok(resp) => {
                if resp.status().is_success() {
                    if let Ok(body) = resp.text().await {
                        if body.contains(&self.model) {
                            self.connected = true;
                            self.status = format!("LLM: {} ready", self.model);
                            return true;
                        } else {
                            self.status = format!("LLM: model '{}' not found. Run: ollama pull {}", self.model, self.model);
                        }
                    }
                } else {
                    self.status = format!("LLM: Ollama returned {}", resp.status());
                }
            }
            Err(_) => {
                self.status = "LLM: Ollama not running. Run: ollama serve".to_string();
            }
        }
        self.connected = false;
        false
    }

    /// Analyze current market state and return a trading signal
    pub async fn analyze(&mut self, snapshot: &MarketSnapshot) -> LlmAnalysis {
        let prompt = build_prompt(snapshot);
        let start = Instant::now();

        let request = OllamaRequest {
            model: self.model.clone(),
            prompt,
            stream: false,
            options: OllamaOptions {
                temperature: 0.3,
                num_predict: 200,
                top_p: 0.9,
            },
        };

        let url = format!("{}/api/generate", self.base_url);

        match self.client.post(&url).json(&request).send().await {
            Ok(resp) => {
                if resp.status().is_success() {
                    match resp.json::<OllamaResponse>().await {
                        Ok(ollama_resp) => {
                            let latency = start.elapsed().as_millis();
                            let analysis = parse_response(&ollama_resp.response, latency);
                            self.last_analysis = analysis.clone();
                            self.analysis_count += 1;
                            self.connected = true;
                            self.status = format!(
                                "LLM: {} | #{} | {}ms",
                                analysis.signal, self.analysis_count, latency
                            );
                            analysis
                        }
                        Err(e) => {
                            self.status = format!("LLM: parse error: {}", e);
                            self.last_analysis.clone()
                        }
                    }
                } else {
                    self.status = format!("LLM: API error {}", resp.status());
                    self.last_analysis.clone()
                }
            }
            Err(e) => {
                self.connected = false;
                self.status = format!("LLM: request failed: {}", e);
                self.last_analysis.clone()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prompt builder — feeds structured market data to the LLM
// ---------------------------------------------------------------------------

fn build_prompt(s: &MarketSnapshot) -> String {
    format!(
        r#"You are a crypto trading signal bot analyzing a Polymarket prediction market.

MARKET: {question}
CURRENT STATE:
- Price: {price:.4} (5min change: {change:+.2}%)
- Bid: {bid:.4} | Ask: {ask:.4} | Spread: {spread:.4}
- Book Imbalance: {imb_pct:.0}% {imb_dir}{imb_alert}
- BTC Prices -> Binance: ${binance:.2} | RTDS: ${rtds:.2} | Chainlink: ${chainlink:.2}
- Edge Signal: {edge_status} {edge_detail}
- Recent Trades: {buys} buys / {sells} sells (total: {total})

Based on this data, provide a trading signal. You MUST respond in EXACTLY this format:
SIGNAL: [LONG or SHORT or HOLD]
CONFIDENCE: [HIGH or MEDIUM or LOW]
REASON: [One sentence explaining why]"#,
        question = s.market_question,
        price = s.price,
        change = s.change_pct,
        bid = s.best_bid,
        ask = s.best_ask,
        spread = s.spread,
        imb_pct = s.book_imbalance_pct,
        imb_dir = s.book_direction,
        imb_alert = if s.book_alert { " [ALERT]" } else { "" },
        binance = s.binance_btc,
        rtds = s.rtds_btc,
        chainlink = s.chainlink_btc,
        edge_status = if s.edge_active {
            format!("ACTIVE {}", s.edge_direction)
        } else {
            "INACTIVE".to_string()
        },
        edge_detail = if s.edge_active {
            format!("(delta: {:+.4}%, strength: {:.0}%)", s.edge_delta_pct, s.edge_strength * 100.0)
        } else {
            String::new()
        },
        buys = s.recent_trades_buy,
        sells = s.recent_trades_sell,
        total = s.total_trade_count,
    )
}

// ---------------------------------------------------------------------------
// Parse LLM response into structured analysis
// ---------------------------------------------------------------------------

fn parse_response(raw: &str, latency_ms: u128) -> LlmAnalysis {
    let text = raw.trim();

    // Extract SIGNAL
    let signal = extract_field(text, "SIGNAL:")
        .unwrap_or_else(|| {
            // Fallback: look for keywords
            let upper = text.to_uppercase();
            if upper.contains("LONG") || upper.contains("BUY") {
                "LONG".to_string()
            } else if upper.contains("SHORT") || upper.contains("SELL") {
                "SHORT".to_string()
            } else {
                "HOLD".to_string()
            }
        });

    // Extract CONFIDENCE
    let confidence = extract_field(text, "CONFIDENCE:")
        .unwrap_or_else(|| "MEDIUM".to_string());

    // Extract REASON
    let reasoning = extract_field(text, "REASON:")
        .unwrap_or_else(|| {
            // Use first line as fallback
            text.lines()
                .find(|l| !l.trim().is_empty() && !l.starts_with("SIGNAL") && !l.starts_with("CONFIDENCE"))
                .unwrap_or("No reasoning provided")
                .trim()
                .to_string()
        });

    LlmAnalysis {
        signal: normalize_signal(&signal),
        confidence: normalize_confidence(&confidence),
        reasoning: reasoning.chars().take(200).collect(),
        raw_response: text.to_string(),
        timestamp: Instant::now(),
        latency_ms,
    }
}

fn extract_field(text: &str, prefix: &str) -> Option<String> {
    for line in text.lines() {
        let trimmed = line.trim();
        let upper = trimmed.to_uppercase();
        if upper.starts_with(&prefix.to_uppercase()) {
            let value = trimmed[prefix.len()..].trim().to_string();
            if !value.is_empty() {
                return Some(value);
            }
        }
    }
    None
}

fn normalize_signal(s: &str) -> String {
    let upper = s.to_uppercase();
    if upper.contains("LONG") || upper.contains("BUY") {
        "LONG".to_string()
    } else if upper.contains("SHORT") || upper.contains("SELL") {
        "SHORT".to_string()
    } else {
        "HOLD".to_string()
    }
}

fn normalize_confidence(s: &str) -> String {
    let upper = s.to_uppercase();
    if upper.contains("HIGH") {
        "HIGH".to_string()
    } else if upper.contains("LOW") {
        "LOW".to_string()
    } else {
        "MEDIUM".to_string()
    }
}
