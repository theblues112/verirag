# VeriRAG

A Vietnamese-English hybrid-search RAG system with cross-encoder reranking and citation verification.

## Scope

The system is designed to support:

- Vietnamese queries over Vietnamese documents
- English queries over English documents
- English queries over Vietnamese documents
- Vietnamese queries over English documents
- Mixed Vietnamese-English queries

## Planned Architecture

Dense Retrieval + BM25

        ↓
        
Reciprocal Rank Fusion

        ↓
        
Cross-Encoder Reranking

        ↓
        
LLM Answer Generation

        ↓

Claim-Level Citation Verification

## Current Status

🚧 In development.

Current milestone: build the basic document ingestion and dense-retrieval baseline.
