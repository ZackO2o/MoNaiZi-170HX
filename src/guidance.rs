//! MoNaiZi v12.8 — Native Pure-Rust `llguidance` Structured Outputs Engine
//!
//! Compiles a `TokTrie` + `ParserFactory` from `tokenizer.json` ONCE at startup, then spawns
//! lightweight per-request `GuidanceMatcher` instances for OpenAI `response_format`
//! (`json_object`, `json_schema`, `regex`, `lark`). Zero Python, 0.00 ms overhead when unused!

use anyhow::{anyhow, Result};
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use llguidance::toktrie::TokEnv;
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use toktrie_hf_tokenizers::ByteTokenizer;

#[derive(Debug, Clone)]
pub enum ResponseConstraint {
    JsonObject,
    JsonSchema { schema: Value },
    Regex { pattern: String },
    Lark { grammar: String },
}

pub fn parse_response_format(rf: &Value) -> Result<Option<ResponseConstraint>> {
    let Some(obj) = rf.as_object() else {
        return Ok(None);
    };
    let kind = obj
        .get("type")
        .and_then(|v| v.as_str())
        .unwrap_or("text");
    match kind {
        "text" => Ok(None),
        "json_object" => Ok(Some(ResponseConstraint::JsonObject)),
        "json_schema" => {
            let js = obj
                .get("json_schema")
                .and_then(|v| v.as_object())
                .ok_or_else(|| anyhow!("response_format.json_schema object is required"))?;
            let schema = js
                .get("schema")
                .cloned()
                .ok_or_else(|| anyhow!("response_format.json_schema.schema is required"))?;
            Ok(Some(ResponseConstraint::JsonSchema { schema }))
        }
        "regex" => {
            let pat = obj
                .get("regex")
                .and_then(|v| v.as_str())
                .or_else(|| obj.get("pattern").and_then(|v| v.as_str()))
                .ok_or_else(|| anyhow!("response_format.regex pattern string is required"))?;
            Ok(Some(ResponseConstraint::Regex {
                pattern: pat.to_string(),
            }))
        }
        "lark" | "grammar" => {
            let g = obj
                .get("lark")
                .and_then(|v| v.as_str())
                .or_else(|| obj.get("grammar").and_then(|v| v.as_str()))
                .ok_or_else(|| anyhow!("response_format.lark grammar string is required"))?;
            Ok(Some(ResponseConstraint::Lark {
                grammar: g.to_string(),
            }))
        }
        other => Err(anyhow!("unsupported response_format.type '{}'", other)),
    }
}

#[derive(Clone)]
pub struct GuidanceFactory {
    factory: Arc<ParserFactory>,
    vocab_size: usize,
}

impl GuidanceFactory {
    pub fn from_tokenizer_file(tokenizer_path: &Path, eos_token_id: u32) -> Result<Self> {
        let mut bt = ByteTokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow!("ByteTokenizer load failed: {}", e))?;
        bt.set_eos_token(eos_token_id);
        let tok_env: TokEnv = bt
            .into_tok_env(None)
            .map_err(|e| anyhow!("TokEnv build failed: {}", e))?;
        let vocab_size = tok_env.tok_trie().vocab_size();
        let factory = ParserFactory::new_simple(&tok_env)
            .map_err(|e| anyhow!("ParserFactory init failed: {}", e))?;
        Ok(Self {
            factory: Arc::new(factory),
            vocab_size,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn create_matcher(&self, constraint: &ResponseConstraint) -> Result<GuidanceMatcher> {
        let grammar = match constraint {
            ResponseConstraint::JsonObject => {
                TopLevelGrammar::from_json_schema(json!({ "type": "object" }))
            }
            ResponseConstraint::JsonSchema { schema } => {
                TopLevelGrammar::from_json_schema(schema.clone())
            }
            ResponseConstraint::Regex { pattern } => TopLevelGrammar {
                grammars: vec![GrammarWithLexer::from_regex(pattern)],
                max_tokens: None,
            },
            ResponseConstraint::Lark { grammar } => TopLevelGrammar::from_lark(grammar.clone()),
        };
        let parser = self
            .factory
            .create_parser(grammar)
            .map_err(|e| anyhow!("llguidance grammar compile error: {}", e))?;
        Ok(GuidanceMatcher {
            matcher: Matcher::new(Ok(parser)),
        })
    }
}

pub struct GuidanceMatcher {
    matcher: Matcher,
}

impl GuidanceMatcher {
    pub fn is_stopped(&self) -> bool {
        self.matcher.is_stopped()
    }

    /// Computes compact `u32` token bitmask (`word = tok >> 5`, `bit = tok & 31`).
    pub fn compute_mask_words(&mut self) -> Result<Option<Vec<u32>>> {
        if self.matcher.is_stopped() {
            return Ok(None);
        }
        let vob = self
            .matcher
            .compute_mask()
            .map_err(|e| anyhow!("llguidance compute_mask failed: {}", e))?;
        Ok(Some(vob.as_slice().to_vec()))
    }

    pub fn commit_token(&mut self, token_id: u32) -> Result<()> {
        if self.matcher.is_stopped() {
            return Ok(());
        }
        self.matcher
            .consume_token(token_id)
            .map_err(|e| anyhow!("llguidance consume_token({}) failed: {}", token_id, e))?;
        Ok(())
    }
}
