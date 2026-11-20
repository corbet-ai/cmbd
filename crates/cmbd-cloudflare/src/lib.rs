// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! cmbd backend for Cloudflare Workers AI (REST).
//!
//! `POST {base}/accounts/{account}/ai/run/{model}` with a Bearer token and
//! the body `{"input": [texts...]}` (the singular `{"text": ...}` shape is
//! rejected with code 5006). The answer is OpenAI-style
//! `result.data[i].embedding`; the response header `cf-ai-neurons` reports the
//! exact metered cost of the call, which is returned in [`Embedded::cost`].
//!
//! Cost hook: give the embedder a [`Meter`]. Per request it calls
//! `reserve(estimate)` before the call, then `commit(estimate, actual)` with the
//! metered cost, or `release(estimate)` when the call fails.

use cmbd::{
    Cost, EMBEDDING_GEMMA_2, EmbedOptions, Embedded, Embedder, Error, Meter, ModelPreset, NoMeter,
    Result, finish,
};
use serde_json::{Value, json};
use std::sync::Arc;

pub const DEFAULT_BASE_URL: &str = "https://api.cloudflare.com/client/v4";

/// Neurons per character, measured: 8 texts of about 1,500 characters cost
/// about 0.36 Neurons, i.e. 0.03 per 1,000 characters. Used only for the
/// pre-call estimate; the actual cost comes from `cf-ai-neurons`.
pub const DEFAULT_NEURONS_PER_1K_CHARS: f64 = 0.03;

pub struct CloudflareEmbedder {
    account: String,
    token: String,
    base_url: String,
    preset: ModelPreset,
    meter: Arc<dyn Meter>,
    max_batch: usize,
    neurons_per_1k_chars: f64,
    agent: ureq::Agent,
}

impl std::fmt::Debug for CloudflareEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CloudflareEmbedder")
            .field("account", &self.account)
            .field("base_url", &self.base_url)
            .field("model", &self.preset.id)
            .finish_non_exhaustive() // never the token
    }
}

impl CloudflareEmbedder {
    /// EmbeddingGemma 2 on the given account.
    pub fn new(account: impl Into<String>, token: impl Into<String>) -> Self {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build()
            .into();
        Self {
            account: account.into(),
            token: token.into(),
            base_url: DEFAULT_BASE_URL.into(),
            preset: EMBEDDING_GEMMA_2,
            meter: Arc::new(NoMeter),
            max_batch: 32,
            neurons_per_1k_chars: DEFAULT_NEURONS_PER_1K_CHARS,
            agent,
        }
    }

    /// Override the API root (tests point it at a local mock).
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into().trim_end_matches('/').to_string();
        self
    }

    pub fn meter(mut self, meter: Arc<dyn Meter>) -> Self {
        self.meter = meter;
        self
    }

    /// Texts per request (default 32).
    pub fn max_batch(mut self, n: usize) -> Self {
        self.max_batch = n.max(1);
        self
    }

    pub fn neurons_per_1k_chars(mut self, rate: f64) -> Self {
        self.neurons_per_1k_chars = rate;
        self
    }

    fn cf_model(&self) -> &'static str {
        self.preset
            .cloudflare_id
            .expect("preset served by Workers AI")
    }

    fn request(&self, batch: &[String]) -> Result<(Vec<Vec<f32>>, Option<f64>)> {
        let url = format!(
            "{}/accounts/{}/ai/run/{}",
            self.base_url,
            self.account,
            self.cf_model()
        );
        let mut resp = self
            .agent
            .post(&url)
            .header("Authorization", &format!("Bearer {}", self.token))
            .send_json(json!({ "input": batch }))
            .map_err(|e| Error::Backend(format!("request failed: {e}")))?;
        let status = resp.status().as_u16();
        let neurons = resp
            .headers()
            .get("cf-ai-neurons")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().parse::<f64>().ok());
        let body: Value = resp
            .body_mut()
            .read_json()
            .map_err(|e| Error::Backend(format!("status {status}, unreadable body: {e}")))?;
        if status != 200 || body["success"] == Value::Bool(false) {
            return Err(Error::Backend(format!(
                "status {status}: {}",
                body["errors"]
            )));
        }
        let data = body["result"]["data"]
            .as_array()
            .ok_or_else(|| Error::Backend("answer has no result.data".into()))?;
        let vectors = data
            .iter()
            .map(|d| {
                d["embedding"]
                    .as_array()
                    .ok_or_else(|| Error::Backend("entry has no embedding".into()))?
                    .iter()
                    .map(|x| {
                        x.as_f64()
                            .map(|f| f as f32)
                            .ok_or_else(|| Error::Backend("non-numeric embedding value".into()))
                    })
                    .collect::<Result<Vec<f32>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        if vectors.len() != batch.len() {
            return Err(Error::Backend(format!(
                "sent {} texts, got {} vectors",
                batch.len(),
                vectors.len()
            )));
        }
        Ok((vectors, neurons))
    }
}

impl Embedder for CloudflareEmbedder {
    fn preset(&self) -> &ModelPreset {
        &self.preset
    }

    fn backend(&self) -> &str {
        "cloudflare"
    }

    fn embed(&self, texts: &[&str], options: &EmbedOptions) -> Result<Embedded> {
        if options
            .max_tokens
            .is_some_and(|m| m != self.preset.max_tokens)
        {
            return Err(Error::Unsupported(
                "Workers AI truncates server-side; a custom max_tokens cannot be applied".into(),
            ));
        }
        let rendered: Vec<String> = texts.iter().map(|t| options.prompt.apply(t)).collect();
        let mut vectors = Vec::with_capacity(rendered.len());
        let mut total = 0.0;
        let mut metered = false;
        for batch in rendered.chunks(self.max_batch) {
            let chars: usize = batch.iter().map(|t| t.chars().count()).sum();
            let estimate = Cost {
                neurons: chars as f64 / 1000.0 * self.neurons_per_1k_chars,
            };
            self.meter.reserve(estimate)?;
            match self.request(batch) {
                Ok((raw, neurons)) => {
                    match neurons {
                        Some(n) => {
                            self.meter.commit(estimate, Cost { neurons: n });
                            total += n;
                            metered = true;
                        }
                        // No header: the estimate is all we know.
                        None => self.meter.commit(estimate, estimate),
                    }
                    for r in raw {
                        vectors.push(finish(
                            &self.preset,
                            "cloudflare",
                            Some(self.cf_model()),
                            options,
                            r,
                        )?);
                    }
                }
                Err(e) => {
                    self.meter.release(estimate);
                    return Err(e);
                }
            }
        }
        Ok(Embedded {
            vectors,
            cost: metered.then_some(Cost { neurons: total }),
        })
    }
}
