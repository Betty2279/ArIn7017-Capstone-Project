# Bilingual Amharic/English Job NER - Capstone Project

**Repository:** https://github.com/Betty2279/ArIn7017-Capstone-Project  
**Course:** ArIn7017 Capstone Project (MSc in Artificial Intelligence, AASTU)  
**Author:** Bethelhem Wendosen Zeleke (bethelhemwendosen1@gmail.com)

## Overview
End-to-end bilingual Amharic/English Job Named Entity Recognition (`COMPANY`, `JOB_TITLE`, `LOCATION`) pipeline comparing a Logistic Regression baseline (`0.7955` strict micro F1) against `Davlan/afro-xlmr-base` (`0.8106` strict micro F1).

## Setup & Reproduction
## Data Source
Self-collected bilingual Amharic/English job postings from Telegram channels (December 2026), scrubbed for PII via `scripts/02_anonymize_pii.py` and follow-up redaction before splitting into `train.json`, `val.json`, and `test.json`. Raw exports (`data/raw/`) and unredacted CSVs are excluded from Git.
