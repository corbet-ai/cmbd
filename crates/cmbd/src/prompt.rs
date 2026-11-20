// SPDX-License-Identifier: LGPL-3.0-only WITH LGPL-3.0-linking-exception
// Copyright 2026 Julian Y. Richard Corbet

use crate::{Error, Result};

/// Task prefix (the model card calls them "task instruction prefixes").
///
/// The default is [`Prompt::None`]: no prefix. The prefixes below are the ones
/// the EmbeddingGemma 2 model card prescribes (section "Task Instruction
/// Prefixes"); omitting them "still works but reduces precision". Apply the
/// query prefix to queries and [`Prompt::Document`] to corpus items for
/// asymmetric tasks; for symmetric tasks use the same prefix on all inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Prompt {
    /// No prefix (our default).
    None,
    SearchQuery,
    QuestionAnswering,
    FactChecking,
    CodeRetrieval,
    Classification,
    Clustering,
    SentenceSimilarity,
    /// Corpus item without title: `title: none | text: `.
    Document,
}

impl Prompt {
    pub const ALL: [Prompt; 9] = [
        Prompt::None,
        Prompt::SearchQuery,
        Prompt::QuestionAnswering,
        Prompt::FactChecking,
        Prompt::CodeRetrieval,
        Prompt::Classification,
        Prompt::Clustering,
        Prompt::SentenceSimilarity,
        Prompt::Document,
    ];

    /// Stable identifier recorded in provenance.
    pub fn id(self) -> &'static str {
        match self {
            Prompt::None => "none",
            Prompt::SearchQuery => "search_query",
            Prompt::QuestionAnswering => "question_answering",
            Prompt::FactChecking => "fact_checking",
            Prompt::CodeRetrieval => "code_retrieval",
            Prompt::Classification => "classification",
            Prompt::Clustering => "clustering",
            Prompt::SentenceSimilarity => "sentence_similarity",
            Prompt::Document => "document",
        }
    }

    pub fn from_id(id: &str) -> Result<Prompt> {
        Prompt::ALL
            .into_iter()
            .find(|p| p.id() == id)
            .ok_or_else(|| Error::Unsupported(format!("unknown prompt id {id:?}")))
    }

    /// The literal prefix text for EmbeddingGemma 2.
    pub fn prefix(self) -> &'static str {
        match self {
            Prompt::None => "",
            Prompt::SearchQuery => "task: search result | query: ",
            Prompt::QuestionAnswering => "task: question answering | query: ",
            Prompt::FactChecking => "task: fact checking | query: ",
            Prompt::CodeRetrieval => "task: code retrieval | query: ",
            Prompt::Classification => "task: classification | query: ",
            Prompt::Clustering => "task: clustering | query: ",
            Prompt::SentenceSimilarity => "task: sentence similarity | query: ",
            Prompt::Document => "title: none | text: ",
        }
    }

    /// Text as it is sent to the model.
    pub fn apply(self, text: &str) -> String {
        format!("{}{}", self.prefix(), text)
    }

    /// A titled document: `title: {title} | text: {text}`. Its provenance
    /// prompt is [`Prompt::Document`]; pass the result with [`Prompt::None`]
    /// to avoid a second prefix, and record `document` yourself.
    pub fn titled_document(title: &str, text: &str) -> String {
        format!("title: {title} | text: {text}")
    }

    /// Whether a vector made with `self` may be compared with one made with
    /// `other`: the same prompt, or a query-side prefix against a document
    /// (the asymmetric retrieval pairing the model is trained for).
    pub fn pairs_with(self, other: Prompt) -> bool {
        use Prompt::*;
        if self == other {
            return true;
        }
        let query_side = |p| {
            matches!(
                p,
                SearchQuery | QuestionAnswering | FactChecking | CodeRetrieval
            )
        };
        (query_side(self) && other == Document) || (self == Document && query_side(other))
    }
}

/// A prompt scheme: which prefix queries get and which corpus items get.
/// Recorded per vector through [`Prompt::id`], so the scheme is part of
/// provenance and vectors of different schemes cannot be mixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptScheme {
    pub name: &'static str,
    pub query: Prompt,
    pub document: Prompt,
}

impl PromptScheme {
    /// No task prefix anywhere (the charter's wording).
    pub const NONE: PromptScheme = PromptScheme {
        name: "none",
        query: Prompt::None,
        document: Prompt::None,
    };
    /// The model card's retrieval scheme: `SearchQuery` for queries,
    /// `Document` for corpus items.
    pub const CARD: PromptScheme = PromptScheme {
        name: "card",
        query: Prompt::SearchQuery,
        document: Prompt::Document,
    };
}
