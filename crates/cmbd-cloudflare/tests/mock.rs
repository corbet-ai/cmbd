// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

//! The Cloudflare backend against a local mock; no network, no token.

use cmbd::{Cost, EmbedOptions, Embedder, Error, Format, Meter, Prompt, Result};
use cmbd_cloudflare::CloudflareEmbedder;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};

type Seen = Arc<Mutex<Vec<(String, String)>>>;

/// Serve `responses` (status, extra headers, body) one per connection and
/// return the base URL plus the captured requests (head + body).
fn mock(responses: Vec<(u16, &'static str, String)>) -> (String, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s2 = seen.clone();
    std::thread::spawn(move || {
        for (status, headers, body) in responses {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let (head, mut rest) = loop {
                let n = sock.read(&mut chunk).unwrap();
                buf.extend_from_slice(&chunk[..n]);
                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break (
                        String::from_utf8_lossy(&buf[..p]).to_string(),
                        buf[p + 4..].to_vec(),
                    );
                }
            };
            let len: usize = head
                .lines()
                .find_map(|l| {
                    l.to_ascii_lowercase()
                        .strip_prefix("content-length:")
                        .map(|v| v.trim().parse().unwrap())
                })
                .unwrap_or(0);
            while rest.len() < len {
                let n = sock.read(&mut chunk).unwrap();
                rest.extend_from_slice(&chunk[..n]);
            }
            s2.lock()
                .unwrap()
                .push((head, String::from_utf8(rest).unwrap()));
            let resp = format!(
                "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\n{headers}content-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            sock.write_all(resp.as_bytes()).unwrap();
        }
    });
    (url, seen)
}

fn answer(n: usize) -> String {
    let data: Vec<_> = (0..n)
        .map(|i| {
            let v: Vec<f64> = (0..768)
                .map(|j| ((i + j) as f64 * 0.1).sin() * 3.0)
                .collect();
            serde_json::json!({"object": "embedding", "embedding": v, "index": i})
        })
        .collect();
    serde_json::json!({"result": {"object": "list", "data": data, "shape": [n, 768]}, "success": true, "errors": [], "messages": []})
        .to_string()
}

#[derive(Default)]
struct Ledger(Mutex<Vec<String>>);
impl Meter for Ledger {
    fn reserve(&self, e: Cost) -> Result<()> {
        if e.neurons > 100.0 {
            return Err(Error::Denied("over budget".into()));
        }
        self.0
            .lock()
            .unwrap()
            .push(format!("reserve {:.4}", e.neurons));
        Ok(())
    }
    fn commit(&self, e: Cost, a: Cost) {
        self.0
            .lock()
            .unwrap()
            .push(format!("commit {:.4} -> {:.2}", e.neurons, a.neurons));
    }
    fn release(&self, e: Cost) {
        self.0
            .lock()
            .unwrap()
            .push(format!("release {:.4}", e.neurons));
    }
}

#[test]
fn request_shape_cost_and_provenance() {
    let (url, seen) = mock(vec![(200, "cf-ai-neurons: 0.36\r\n", answer(2))]);
    let ledger = Arc::new(Ledger::default());
    let e = CloudflareEmbedder::new("acct1", "secret-token")
        .base_url(url)
        .meter(ledger.clone());
    let out = e
        .embed(
            &["alpha", "beta"],
            &EmbedOptions {
                dims: Some(256),
                format: Format::Int8,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(out.cost.unwrap().neurons, 0.36);
    assert_eq!(out.vectors.len(), 2);
    let p = out.vectors[0].provenance();
    assert_eq!(p.model, "google/embeddinggemma-2");
    assert_eq!(p.backend, "cloudflare");
    assert_eq!(
        p.backend_model.as_deref(),
        Some("@cf/google/embeddinggemma-2")
    );
    assert_eq!(
        (p.dims, p.format, p.prompt.as_str()),
        (256, Format::Int8, "none")
    );

    let (head, body) = seen.lock().unwrap()[0].clone();
    assert!(
        head.starts_with("POST /accounts/acct1/ai/run/@cf/google/embeddinggemma-2 "),
        "{head}"
    );
    assert!(
        head.to_ascii_lowercase()
            .contains("authorization: bearer secret-token")
    );
    let b: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(b, serde_json::json!({"input": ["alpha", "beta"]}));

    let log = ledger.0.lock().unwrap().clone();
    assert_eq!(log.len(), 2);
    assert!(
        log[0].starts_with("reserve") && log[1].ends_with("-> 0.36"),
        "{log:?}"
    );
}

#[test]
fn prompt_is_applied_and_batches_are_split() {
    let (url, seen) = mock(vec![
        (200, "cf-ai-neurons: 0.1\r\n", answer(2)),
        (200, "cf-ai-neurons: 0.05\r\n", answer(1)),
    ]);
    let e = CloudflareEmbedder::new("a", "t").base_url(url).max_batch(2);
    let out = e
        .embed(
            &["x", "y", "z"],
            &EmbedOptions {
                prompt: Prompt::SearchQuery,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(out.vectors.len(), 3);
    assert!((out.cost.unwrap().neurons - 0.15).abs() < 1e-12);
    let b: serde_json::Value = serde_json::from_str(&seen.lock().unwrap()[0].1).unwrap();
    assert_eq!(b["input"][0], "task: search result | query: x");
    assert_eq!(out.vectors[0].provenance().prompt, "search_query");
}

#[test]
fn errors_release_the_reservation() {
    let body = r#"{"success":false,"errors":[{"code":5006,"message":"bad input"}],"result":null}"#;
    let (url, _) = mock(vec![(400, "", body.to_string())]);
    let ledger = Arc::new(Ledger::default());
    let e = CloudflareEmbedder::new("a", "t")
        .base_url(url)
        .meter(ledger.clone());
    let err = e.embed(&["x"], &EmbedOptions::default()).unwrap_err();
    assert!(err.to_string().contains("5006"), "{err}");
    assert!(ledger.0.lock().unwrap()[1].starts_with("release"));
}

#[test]
fn meter_can_refuse_before_any_request() {
    let (url, seen) = mock(vec![]);
    let e = CloudflareEmbedder::new("a", "t")
        .base_url(url)
        .meter(Arc::new(Ledger::default()));
    let big = "x".repeat(4_000_000);
    assert!(matches!(
        e.embed(&[&big], &EmbedOptions::default()),
        Err(Error::Denied(_))
    ));
    assert!(seen.lock().unwrap().is_empty());
}
