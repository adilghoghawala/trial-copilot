# Clinical Trial Matching Copilot  
**GenAI-Powered Precision Medicine Screening for NSCLC**

A retrieval-augmented AI system that matches patient summaries to relevant oncology clinical trials and generates structured, explainable eligibility assessments.

This project demonstrates end-to-end ownership across:
- Data ingestion
- Vector retrieval
- LLM-based reasoning
- Structured validation
- API deployment

---

## Overview

Physicians often manually review long, unstructured clinical trial eligibility criteria to determine patient eligibility. This process is:

- Time-consuming  
- Ambiguous  
- Prone to oversight  

This system builds a **Clinical Trial Matching Copilot** that:

1. Pulls live trial data from ClinicalTrials.gov  
2. Embeds and indexes eligibility criteria  
3. Retrieves top relevant trials via vector similarity  
4. Uses a grounded LLM to generate structured eligibility verdicts  
5. Returns explainable results via a FastAPI backend  

---
