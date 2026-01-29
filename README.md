# Closed-Book Financial Chatbot

A financial chatbot that answers questions **ONLY** using two local CSV files (`holdings.csv` and `trades.csv`). The chatbot does not use the internet or external knowledge. If an answer cannot be derived strictly from the CSV data, it responds with: **"Sorry can not find the answer"**.

## System Constraints

- Fully open-source stack
- Runs locally on macOS (Apple Silicon M1, 8GB RAM)
- No cloud APIs
- No proprietary models
- LLM is required (Qwen2-0.5B-Instruct, ≤1B parameters) for intent classification only

## Architecture

### 1. NLU Layer (`chatbot/nlu.py`)

**Purpose**: Extracts intent and entities from user queries.

**How it works**:
- Uses Qwen2-0.5B-Instruct (0.5B parameters) for intent classification
- Uses spaCy small English model for entity extraction
- Uses regex patterns for validation and fallback
- Extracts: intent, PortfolioName, date/year, metric, N (for ranking)
- Validates portfolio names against CSV data (prevents hallucination)
- LLM ONLY classifies intent - never generates answers

**Input**: User query string
**Output**: `ExtractedIntent` with intent, portfolio_name, year, metric

**Why no hallucination**:
- Only extracts entities that exist in query text
- Portfolio names must exist in valid_portfolios list
- Years extracted only if explicitly mentioned
- Returns None for ambiguous cases

### 2. Query Engine (`chatbot/query_engine.py`)

**Purpose**: Executes pandas queries on CSV data.

**How it works**:
- Loads `holdings.csv` and `trades.csv` on initialization
- Validates required columns exist
- Provides methods for each supported intent:
  - `get_holdings_count()`: Counts distinct SecurityId
  - `get_trades_count()`: Counts trade rows
  - `get_yearly_performance()`: Groups PL_YTD by year
  - `get_pnl_summary()`: Sums PnL metrics (PL_YTD, PL_MTD, PL_QTD, PL_DTD)

**Input**: ExtractedIntent with intent and entities
**Output**: Query result (int, dict, or None)

**Why no hallucination**:
- Only uses columns that exist in CSV schema
- No data imputation or guessing
- Returns None if portfolio doesn't exist
- All operations are deterministic pandas operations

### 3. Guardrails (`chatbot/guardrails.py`)

**Purpose**: Prevents hallucination and verifies answer source.

**How it works**:
- Blocks responses referencing external knowledge (market, news, etc.)
- Verifies answer source is CSV data
- Sanitizes answers to remove assumptions
- Enforces fallback message when needed

**Input**: Answer string and query result
**Output**: Boolean (safe/unsafe) or sanitized answer

**Why no hallucination**:
- Hard blocks any response referencing external knowledge
- Verifies answer is based on query_result (CSV data)
- Returns fallback if verification fails

### 4. Main Chatbot (`chatbot/chatbot.py`)

**Purpose**: Orchestrates NLU, Query Engine, and Guardrails.

**How it works**:
1. Receives user query
2. Extracts intent via NLU
3. Executes query via Query Engine
4. Formats answer
5. Verifies answer via Guardrails
6. Returns answer or fallback

**Input**: User query string
**Output**: Answer string or "Sorry can not find the answer"

## Supported Intents

1. **Total number of holdings for a portfolio**
   - Example: "How many holdings does Garfield have?"
   - Query: `get_holdings_count(portfolio_name="Garfield")`
   - Returns: Integer count

2. **Total number of trades for a portfolio**
   - Example: "How many trades for Heather in 2023?"
   - Query: `get_trades_count(portfolio_name="Heather", year=2023)`
   - Returns: Integer count

3. **Yearly performance comparison using PnL**
   - Example: "Yearly performance for MNC Investment Fund"
   - Query: `get_yearly_performance(portfolio_name="MNC Investment Fund")`
   - Returns: Dictionary mapping year to PL_YTD sum

4. **Portfolio-wise PnL summary**
   - Example: "PL_YTD for Garfield"
   - Query: `get_pnl_summary(portfolio_name="Garfield", metric="pl_ytd")`
   - Returns: Dictionary with PnL metrics

## Data Schema

### holdings.csv columns:
```
AsOfDate, OpenDate, CloseDate, ShortName, PortfolioName, StrategyRefShortName,
Strategy1RefShortName, Strategy2RefShortName, CustodianName, DirectionName,
SecurityId, SecurityTypeName, SecName, StartQty, Qty, StartPrice, Price,
StartFXRate, FXRate, MV_Local, MV_Base, PL_DTD, PL_QTD, PL_MTD, PL_YTD
```

### trades.csv columns:
```
id, RevisionId, AllocationId, TradeTypeName, SecurityId, SecurityType, Name,
Ticker, CUSIP, ISIN, TradeDate, SettleDate, Quantity, Price, TradeFXRate,
Principal, Interest, TotalCash, AllocationQTY, AllocationPrincipal,
AllocationInterest, AllocationFees, AllocationCash, PortfolioName,
CustodianName, StrategyName, Strategy1Name, Strategy2Name, Counterparty,
AllocationRule, IsCustomAllocation
```

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Download spaCy English model:
```bash
python -m spacy download en_core_web_sm
```

3. LLM Model (Qwen2-0.5B-Instruct):
   - The model will be automatically downloaded on first use (~1GB)
   - Requires transformers and torch (included in requirements.txt)
   - Runs on CPU (M1 Mac compatible) or GPU if available

## Usage

Run the chatbot:
```bash
python main.py
```

Example queries:
- Total number of holdings or trades for a given fund
- Which funds performed better depending on the yearly Profit and Loss of that fund.
- "How many holdings does Garfield have?"
- "Total trades for Heather in 2023"
- "Yearly performance for MNC Investment Fund"
- "PL_YTD for Garfield"

## Project Structure

```
.
├── chatbot/
│   ├── __init__.py
│   ├── nlu.py              # NLU layer (LLM + spaCy + regex)
│   ├── query_engine.py     # Pandas query engine
│   ├── guardrails.py       # Safety guardrails
│   └── chatbot.py          # Main chatbot interface
├── holdings.csv            # Holdings data
├── trades.csv              # Trades data
├── main.py                 # CLI entry point
├── requirements.txt        # Dependencies
└── README.md              # This file
```

