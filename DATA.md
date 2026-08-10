# Data

## Dataset Availability

The dataset used with P-MVARS is distributed separately from the source-code repository.

Public dataset:

https://www.kaggle.com/datasets/nimafalaki/personalized-financial-transaction-dataset

Raw transaction data are intentionally not duplicated inside this repository.

## Expected Input Format

The reference Stage-01 implementation reads an Excel (`.xlsx`) transaction file.

The following source columns are required:

| Column | Description |
|---|---|
| `user_id` | User/account identifier |
| `date time` | Transaction timestamp |
| `amount` | Transaction amount |
| `dest uk` | Counterparty/destination identifier |
| `type` | Transaction type code |
| `trx uk` | Transaction identifier |

Column names must match the Stage-01 input contract.
