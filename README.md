# P-MVARS

**Personalized Multi-View Anomaly Review Scoring for Digital Financial Transactions**

P-MVARS is a personalized, explainable, and capacity-aware framework for behavioral anomaly ranking in digital financial transactions.

This repository contains the reference implementation and reproducibility materials associated with the P-MVARS research study.

## Overview

P-MVARS analyzes each transaction relative to the user's strictly prior behavioral history and combines multiple complementary behavioral views to produce interpretable anomaly evidence and an operational review ranking.

The core pipeline consists of four stages:

1. Data audit, canonicalization, and privacy-preserving identifier transformation
2. Strictly causal personalized feature engineering
3. Multi-view behavioral anomaly scoring
4. Evidence-gated, capacity-aware operational review queue construction

The implementation is designed to prevent future-information leakage: behavioral features for a transaction are constructed exclusively from information available before that transaction.

## Core Pipeline


Raw Transactions
       |
       v
Stage 01: Audit & Canonicalization
       |
       v
Stage 02: Strictly Causal Feature Engineering
       |
       v
Stage 03: Multi-View Behavioral Scoring
       |
       v
Stage 04: Evidence-Gated P-MVARS Ranking
       |
       v
Capacity-Aware Review Queue