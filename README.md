# Customer Satisfaction Prediction - Customer Support Analytics

**Unified Mentor Data Analyst Internship — Project 3**

---

## Overview

This project analyzes a customer support ticket dataset from a tech products company to uncover the operational and demographic factors that drive customer satisfaction. The analysis spans ticket volume trends, channel performance, satisfaction driver investigation, and a machine learning model that predicts whether a customer will be satisfied, neutral, or dissatisfied based on ticket metadata.

---

## Dataset

**Source:** Customer Support Ticket Dataset  
**Records:** 8,469 support tickets | **Features:** 17  
**Products Covered:** 42 consumer tech products (Canon EOS, GoPro Hero, Amazon Echo, Nest Thermostat, and more)

| Feature | Description |
|---|---|
| Ticket ID | Unique ticket identifier |
| Customer Name / Email | Customer identity (anonymized domain) |
| Customer Age / Gender | Customer demographics |
| Product Purchased | Tech product associated with the ticket |
| Date of Purchase | Purchase date |
| Ticket Type | Technical Issue, Billing Inquiry, Cancellation, Product Inquiry, Refund Request |
| Ticket Subject | Specific subject of the issue |
| Ticket Status | Open, Closed, Pending Customer Response |
| Ticket Priority | Critical, High, Medium, Low |
| Ticket Channel | Email, Phone, Social Media, Chat |
| First Response Time | Timestamp of first agent response |
| Time to Resolution | Timestamp of ticket resolution |
| Customer Satisfaction Rating | Rating 1–5 (available for closed tickets only) |

---

## Project Structure

```
customer-satisfaction-prediction/
│
├── customer_support_tickets.csv          # Raw dataset
├── Customer_Satisfaction_Prediction.ipynb  # Main analysis notebook
├── rf_satisfaction_model.pkl             # Saved Random Forest model
├── satisfaction_scaler.pkl               # Saved StandardScaler
├── satisfaction_features.pkl             # Saved feature list
└── README.md
```

---

## Analytical Workflow

The notebook follows an 8-phase structured data analytics workflow:

**Phase 1 — Data Understanding and Audit**  
Schema inspection, data type verification, missing value assessment, duplicate detection.

**Phase 2 — Data Cleaning and Feature Engineering**  
Datetime parsing, FRT/TTR hour extraction, Response Shift classification (Night / Morning / Afternoon / Evening), Age Group bucketing.

**Phase 3 — EDA: Ticket Volume and Distribution**  
Ticket status breakdown, type/channel/priority distributions, monthly volume trend analysis, top products by ticket volume.

**Phase 4 — Customer Demographics and Behavior**  
Age and gender distribution, tickets by age group, satisfaction scores segmented by demographics.

**Phase 5 — Satisfaction Driver Analysis**  
Satisfaction by ticket type, channel, priority level, response shift, type×channel heatmap, product-level satisfaction ranking.

**Phase 6 — SQL-Style Business Queries**  
Resolution rate by type, channel performance scorecard, high-dissatisfaction segment identification, monthly KPI trend, ticket subject frequency with satisfaction.

**Phase 7 — Machine Learning**  
Multi-class classification (Dissatisfied / Neutral / Satisfied) using Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting. Best model saved to disk.

**Phase 8 — Business Insights and Recommendations**  
Executive summary, key business insights, strategic recommendations, limitations, and conclusion.

---

## Key Findings

- **Resolution rate is only 32.7%** — over two-thirds of all tickets remain open or pending, representing a critical operational backlog.
- **Average satisfaction is 2.99 / 5** — nearly neutral, with 39.8% of resolved customers rated dissatisfied (1 or 2).
- **Refund Requests and Technical Issues** generate the lowest satisfaction scores across all channels and priorities.
- **Chat is the highest-performing channel** by average satisfaction, outperforming Phone and Social Media.
- **Critical priority tickets** form the largest share of all tickets (~25%), suggesting priority classification is not being applied meaningfully.
- **Customer Age and First Response Hour** are the strongest predictors of satisfaction class in the ML model.

---

## Machine Learning Summary

| Model | Test Accuracy |
|---|---|
| Logistic Regression | ~38.3% |
| Decision Tree | ~41.2% |
| **Random Forest** | **~41.5%** |
| Gradient Boosting | ~40.4% |

> Note: Accuracy is limited by the near-uniform distribution of satisfaction ratings in the dataset (synthetic balance across all 5 rating levels). Feature importance rankings from the Random Forest model provide stronger analytical value than raw accuracy in this context.

**Top Features (Random Forest):** Customer Age, FRT Hour, Ticket Subject, Purchase Month, Ticket Type

---

## Tech Stack

- **Language:** Python 3
- **Libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn, joblib
- **Environment:** Jupyter Notebook

---


