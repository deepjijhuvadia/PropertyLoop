"""
NLU Layer: Intent extraction and entity recognition using LLM.

This module extracts:
- intent: One of 8 fixed intent classes
- PortfolioName: Portfolio/fund name from user query
- date/year: Date or year if present
- metric: Specific metric being asked about (PL_YTD, PL_MTD, PL_QTD, PL_DTD)
- N: Number for ranking queries (top N, bottom N)

CRITICAL: This module does NOT generate answers, only extracts structured information
from user queries to route to the query engine.

LLM Usage (REQUIRED):
- Uses Qwen2-0.5B-Instruct (≤1B params) for intent classification
- LLM can ONLY normalize queries, classify intent, extract entities
- LLM MUST NOT generate answers or numeric values
- Uses regex/spaCy for validation and fallback
"""

import re
import json
import spacy
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass
from enum import Enum

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class Intent(Enum):
    """Fixed set of 8 intent classes - NO additional intents allowed."""
    COUNT_HOLDINGS = "COUNT_HOLDINGS"
    COUNT_TRADES = "COUNT_TRADES"
    SINGLE_FUND_PNL = "SINGLE_FUND_PNL"
    YEARLY_FUND_PNL = "YEARLY_FUND_PNL"
    BEST_FUND = "BEST_FUND"
    WORST_FUND = "WORST_FUND"
    RANKING_FUNDS = "RANKING_FUNDS"
    COMPARE_FUNDS = "COMPARE_FUNDS"


@dataclass
class ExtractedIntent:
    """Structured representation of extracted intent and entities."""
    intent: Optional[Intent] = None
    portfolio_names: List[str] = None  # Can be multiple for COMPARE_FUNDS
    year: Optional[int] = None
    metric: Optional[str] = None  # pl_ytd, pl_mtd, pl_qtd, pl_dtd (explicit only)
    count_metric: Optional[str] = None  # "holdings" | "trades" only; no positions/exposure/etc.
    n: Optional[int] = None  # For ranking queries (top N, bottom N)
    confidence: float = 0.0
    
    def __post_init__(self):
        if self.portfolio_names is None:
            self.portfolio_names = []


class NLUEngine:
    """
    Natural Language Understanding engine using regex/spaCy with optional LLM.
    
    WHY NO HALLUCINATION:
    - Only extracts entities that exist in the query text
    - Uses deterministic regex patterns
    - Validates extracted portfolio names against CSV data
    - Never invents or assumes values
    - LLM (if used) only classifies intent, never generates answers
    """
    
    # Allowed COUNT metrics only (schema-defined). No inference.
    ALLOWED_COUNT_METRICS = {"holdings", "trades"}
    # Blocked terms — must NOT map to holdings or trades.
    COUNT_BLOCKED_TERMS = ["positions", "exposure", "assets", "bets", "investments"]
    # Explicit PL metrics only (no "pnl", "performance", "profit and loss" mapping).
    EXPLICIT_PL_METRICS = {"pl_ytd", "pl_mtd", "pl_qtd", "pl_dtd"}
    # Ambiguous phrases that must NOT map to any single PL metric.
    PNL_AMBIGUOUS_PHRASES = ["profit and loss", "profit & loss", "pnl", "performance"]

    # Intent patterns - maps to fixed Intent enum (explicit metrics only)
    INTENT_PATTERNS = {
        Intent.COUNT_HOLDINGS: [
            r'how many holdings',
            r'number of holdings',
            r'total holdings',
            r'count of holdings',
            r'holdings count',
        ],
        Intent.COUNT_TRADES: [
            r'how many trades',
            r'number of trades',
            r'total trades',
            r'count of trades',
            r'trades count',
        ],
        Intent.SINGLE_FUND_PNL: [
            r'pl_ytd',
            r'pl_mtd',
            r'pl_qtd',
            r'pl_dtd',
            r'\bytd\b',
            r'\bmtd\b',
            r'\bqtd\b',
            r'\bdtd\b',
            r'year to date',
            r'month to date',
            r'quarter to date',
            r'day to date',
        ],
        Intent.YEARLY_FUND_PNL: [
            r'yearly.*pl_ytd',
            r'yearly.*pl_mtd',
            r'yearly.*pl_qtd',
            r'yearly.*pl_dtd',
            r'yearly.*ytd',
            r'yearly.*mtd',
            r'yearly.*qtd',
            r'yearly.*dtd',
            r'year.*pl_ytd',
            r'year.*pl_mtd',
            r'year.*pl_qtd',
            r'year.*pl_dtd',
        ],
        Intent.BEST_FUND: [
            r'best.*performing.*fund(?!s)',  # "fund" but not "funds"
            r'best.*fund(?!s)',  # "fund" but not "funds"
            r'highest.*pnl',
            r'highest.*performance',
            r'best.*profit',
        ],
        Intent.WORST_FUND: [
            r'worst.*performing.*fund(?!s)',  # "fund" but not "funds"
            r'worst.*fund(?!s)',  # "fund" but not "funds"
            r'lowest.*pnl',
            r'lowest.*performance',
            r'worst.*profit',
        ],
        Intent.RANKING_FUNDS: [
            r'top.*performing',
            r'top.*funds',  # Plural "funds"
            r'top\s+\d+',  # "top N" pattern
            r'bottom.*performing',
            r'bottom.*funds',  # Plural "funds"
            r'rank.*funds',
            r'funds.*performed.*better',  # Implies ranking
            r'which funds.*perform',  # Implies ranking
        ],
        Intent.COMPARE_FUNDS: [
            r'compare.*funds?',
            r'compare.*performance',
            r'funds?.*vs',
            r'funds?.*versus',
            r'compare.*and',
        ],
    }
    
    # Prediction/future blocking keywords
    PREDICTION_KEYWORDS = [
        r'predict',
        r'forecast',
        r'future',
        r'next year',
        r'expected',
        r'will be',
        r'might be',
    ]
    
    def __init__(self, valid_portfolios: List[str]):
        """
        Initialize NLU engine with required LLM.
        
        Args:
            valid_portfolios: List of valid portfolio names from CSV data.
        """
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "transformers library not found. "
                "Install with: pip install transformers torch"
            )
        
        # Load spaCy small English model (lightweight, runs on M1)
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            raise RuntimeError(
                "spaCy model 'en_core_web_sm' not found. "
                "Install with: python -m spacy download en_core_web_sm"
            )
        
        # Store valid portfolios for validation (prevents hallucination)
        self.valid_portfolios = valid_portfolios
        self.valid_portfolios_lower = [p.lower() for p in valid_portfolios]
        self.portfolio_map = {p.lower(): p for p in valid_portfolios}
        
        # Compile regex patterns for validation
        self.intent_patterns = {}
        for intent, patterns in self.INTENT_PATTERNS.items():
            self.intent_patterns[intent] = [
                re.compile(pattern, re.IGNORECASE) for pattern in patterns
            ]
        
        # Compile prediction blocking patterns
        self.prediction_patterns = [
            re.compile(pattern, re.IGNORECASE) for pattern in self.PREDICTION_KEYWORDS
        ]
        
        # Initialize LLM (REQUIRED)
        self._init_llm()
    
    def _init_llm(self):
        """
        Initialize LLM (Qwen2-0.5B-Instruct, ≤1B parameters).
        
        CRITICAL: LLM is ONLY used for intent classification and entity extraction.
        LLM MUST NOT generate answers or numeric values.
        """
        try:
            # Load model directly (avoids pipeline trust_remote_code conflict)
            # Qwen2-0.5B-Instruct is ≤1B parameters (0.5B)
            model_name = "Qwen/Qwen2-0.5B-Instruct"
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
            # Determine device and dtype
            # M1 Mac: use MPS if available, else CPU
            # CUDA: use GPU if available
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                dtype = torch.float16
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = torch.device("mps")
                dtype = torch.float32  # MPS doesn't support float16 well
            else:
                self.device = torch.device("cpu")
                dtype = torch.float32
            
            self.llm_model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                dtype=dtype  # Use dtype instead of deprecated torch_dtype
            )
            
            # Move model to device
            self.llm_model = self.llm_model.to(self.device)
            
            # Set model to eval mode for inference
            self.llm_model.eval()
            
        except Exception as e:
            raise RuntimeError(
                f"Failed to load LLM model 'Qwen/Qwen2-0.5B-Instruct': {e}. "
                "Make sure transformers and torch are installed. "
                "Model will be downloaded on first use."
            )
    
    def extract_intent(self, query: str) -> ExtractedIntent:
        """
        Extract intent and entities from user query using LLM.
        
        WHY NO HALLUCINATION:
        - LLM only classifies intent from fixed 8-intent list
        - Portfolio names must exist in valid_portfolios list (validated)
        - Years extracted only if explicitly mentioned
        - Hard blocks prediction/future queries
        - Returns None for ambiguous cases
        - Regex/spaCy used for validation and entity extraction
        
        Args:
            query: User's natural language query
            
        Returns:
            ExtractedIntent with extracted information
        """
        # Step 1: Hard block prediction/future queries
        for pattern in self.prediction_patterns:
            if pattern.search(query):
                return ExtractedIntent(intent=None, confidence=0.0)
        
        query_lower = query.lower()
        doc = self.nlp(query)
        
        # Step 2: Use LLM to classify intent
        llm_intent = self._classify_intent_with_llm(query)
        
        # Step 3: Extract entities using regex/spaCy (more reliable for entities)
        portfolio_names = self._extract_portfolio_names(query, doc)
        year = self._extract_year(query, doc)
        metric = self._extract_metric(query)
        n = self._extract_n(query)  # For ranking queries
        
        # Step 4: Validate LLM intent with regex patterns (safety check)
        intent = llm_intent
        if intent:
            # Validate intent makes sense given the query
            validated = False
            if intent in self.intent_patterns:
                patterns = self.intent_patterns[intent]
                for pattern in patterns:
                    if pattern.search(query):
                        validated = True
                        break
            if not validated:
                # LLM gave wrong intent, fall back to regex
                intent = self._classify_intent_with_regex(query)
        else:
            # LLM didn't classify, use regex fallback
            intent = self._classify_intent_with_regex(query)
        
        # Step 5: Validate intent-entity consistency
        
        # GUARDRAIL #1 — COUNT: only "holdings" or "trades"; block positions/exposure/assets/bets/investments
        count_metric = None
        if intent in [Intent.COUNT_HOLDINGS, Intent.COUNT_TRADES]:
            if any(blocked in query_lower for blocked in self.COUNT_BLOCKED_TERMS):
                intent = None
            elif intent == Intent.COUNT_HOLDINGS:
                if "holding" in query_lower:
                    count_metric = "holdings"
                else:
                    intent = None
            elif intent == Intent.COUNT_TRADES:
                if "trade" in query_lower:
                    count_metric = "trades"
                else:
                    intent = None
        
        # GUARDRAIL #2 — PNL: require explicit PL_YTD/PL_MTD/PL_QTD/PL_DTD; no implicit "pnl"/"performance"
        if intent in [Intent.SINGLE_FUND_PNL, Intent.YEARLY_FUND_PNL]:
            if metric is None or metric not in self.EXPLICIT_PL_METRICS:
                intent = None
        
        # COMPARE_FUNDS requires ≥ 2 portfolio names
        if intent == Intent.COMPARE_FUNDS and len(portfolio_names) < 2:
            return ExtractedIntent(intent=None, confidence=0.0)
        
        # BEST_FUND and WORST_FUND should have no portfolio name
        if intent in [Intent.BEST_FUND, Intent.WORST_FUND] and len(portfolio_names) > 0:
            return ExtractedIntent(intent=None, confidence=0.0)
        
        confidence = 0.9 if intent else 0.0
        
        return ExtractedIntent(
            intent=intent,
            portfolio_names=portfolio_names,
            year=year,
            metric=metric,
            count_metric=count_metric,
            n=n,
            confidence=confidence
        )
    
    def _classify_intent_with_llm(self, query: str) -> Optional[Intent]:
        """
        Use LLM to classify intent from fixed 8-intent list.
        
        CRITICAL: LLM only classifies intent, never generates answers.
        
        Args:
            query: User query
            
        Returns:
            Intent enum or None
        """
        # Create structured prompt for intent classification
        intent_list = [intent.value for intent in Intent]
        prompt = f"""You are a financial query classifier. Classify the user query into ONE of these 8 intents:

1. COUNT_HOLDINGS - Count number of holdings
2. COUNT_TRADES - Count number of trades
3. SINGLE_FUND_PNL - Get PnL metrics (PL_YTD, PL_MTD, PL_QTD, PL_DTD) for a single fund
4. YEARLY_FUND_PNL - Get yearly performance for a fund
5. BEST_FUND - Find the best performing fund (singular)
6. WORST_FUND - Find the worst performing fund (singular)
7. RANKING_FUNDS - Rank top/bottom N funds (plural)
8. COMPARE_FUNDS - Compare specific funds (requires 2+ fund names)

User query: "{query}"

Respond with ONLY the intent name (e.g., "COUNT_HOLDINGS") or "NONE" if no intent matches. Do not explain."""

        try:
            # Format for Qwen2 instruct model
            messages = [
                {"role": "user", "content": prompt}
            ]
            
            # Apply chat template and tokenize
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt"
            )
            
            # Move inputs to same device as model
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate with LLM
            with torch.no_grad():  # Disable gradient computation for inference
                outputs = self.llm_model.generate(
                    **inputs,
                    max_new_tokens=20,  # Very short - just intent name
                    temperature=0.1,  # Low temperature for deterministic classification
                    do_sample=False,  # Greedy decoding for consistency
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode only the generated part (exclude input)
            input_length = inputs["input_ids"].shape[-1]
            generated_text = self.tokenizer.decode(
                outputs[0][input_length:],
                skip_special_tokens=True
            ).strip()
            
            # Extract intent from LLM response
            if generated_text:
                response_upper = generated_text.upper()
                
                # Try to find intent name in response
                for intent in Intent:
                    if intent.value in response_upper:
                        return intent
                
                # Try to find intent by partial match
                if 'COUNT' in response_upper and 'HOLDINGS' in response_upper:
                    return Intent.COUNT_HOLDINGS
                elif 'COUNT' in response_upper and 'TRADES' in response_upper:
                    return Intent.COUNT_TRADES
                elif 'SINGLE' in response_upper and 'PNL' in response_upper:
                    return Intent.SINGLE_FUND_PNL
                elif 'YEARLY' in response_upper and 'PNL' in response_upper:
                    return Intent.YEARLY_FUND_PNL
                elif 'BEST' in response_upper and 'FUND' in response_upper and 'FUNDS' not in response_upper:
                    return Intent.BEST_FUND
                elif 'WORST' in response_upper and 'FUND' in response_upper and 'FUNDS' not in response_upper:
                    return Intent.WORST_FUND
                elif 'RANKING' in response_upper or ('TOP' in response_upper and 'FUNDS' in response_upper):
                    return Intent.RANKING_FUNDS
                elif 'COMPARE' in response_upper and 'FUNDS' in response_upper:
                    return Intent.COMPARE_FUNDS
            
            return None
            
        except Exception as e:
            # If LLM fails, return None (will fall back to regex)
            # Don't print error in production, just fall back silently
            return None
    
    def _classify_intent_with_regex(self, query: str) -> Optional[Intent]:
        """
        Fallback: Classify intent using regex patterns.
        
        Args:
            query: User query
            
        Returns:
            Intent enum or None
        """
        # Priority order: more specific intents first
        intent_priority = [
            Intent.COMPARE_FUNDS,
            Intent.RANKING_FUNDS,
            Intent.BEST_FUND,
            Intent.WORST_FUND,
            Intent.COUNT_HOLDINGS,
            Intent.COUNT_TRADES,
            Intent.YEARLY_FUND_PNL,
            Intent.SINGLE_FUND_PNL,
        ]
        
        for intent_candidate in intent_priority:
            if intent_candidate in self.intent_patterns:
                patterns = self.intent_patterns[intent_candidate]
                for pattern in patterns:
                    if pattern.search(query):
                        return intent_candidate
        
        return None
    
    def _extract_portfolio_names(self, query: str, doc) -> List[str]:
        """
        Extract portfolio names from query.
        
        WHY NO HALLUCINATION:
        - Only returns portfolio names that exist in valid_portfolios
        - Returns empty list if no valid match found
        """
        query_lower = query.lower()
        found_portfolios = []
        
        # Try exact substring match against valid portfolios
        for i, portfolio_lower in enumerate(self.valid_portfolios_lower):
            if portfolio_lower in query_lower:
                portfolio_name = self.valid_portfolios[i]
                if portfolio_name not in found_portfolios:
                    found_portfolios.append(portfolio_name)
        
        # Try to find proper nouns that might be portfolio names
        proper_nouns = []
        for token in doc:
            if token.pos_ == "PROPN" or (token.is_title and len(token.text) > 2):
                proper_nouns.append(token.text)
        
        # Check if any proper noun matches a valid portfolio
        if proper_nouns:
            proper_noun_text = " ".join(proper_nouns).lower()
            for i, portfolio_lower in enumerate(self.valid_portfolios_lower):
                if portfolio_lower in proper_noun_text or proper_noun_text in portfolio_lower:
                    portfolio_name = self.valid_portfolios[i]
                    if portfolio_name not in found_portfolios:
                        found_portfolios.append(portfolio_name)
        
        return found_portfolios
    
    def _extract_year(self, query: str, doc) -> Optional[int]:
        """
        Extract year from query.
        
        WHY NO HALLUCINATION:
        - Only extracts years explicitly mentioned (4-digit numbers)
        - Returns None if no year found
        - No assumptions about current year or defaults
        """
        # Look for 4-digit years
        year_pattern = re.compile(r'\b(19|20)\d{2}\b')
        full_year_match = year_pattern.search(query)
        if full_year_match:
            try:
                return int(full_year_match.group())
            except ValueError:
                pass
        
        # Also check spaCy's date entities
        for ent in doc.ents:
            if ent.label_ == "DATE":
                year_match = re.search(r'\b(19|20)\d{2}\b', ent.text)
                if year_match:
                    try:
                        return int(year_match.group())
                    except ValueError:
                        pass
        
        return None
    
    def _extract_metric(self, query: str) -> Optional[str]:
        """
        Extract specific metric from PnL queries.
        
        WHY NO HALLUCINATION:
        - Only matches against known metric names from CSV schema
        - Returns None if ambiguous
        """
        query_lower = query.lower()
        
        # Known metrics from holdings.csv schema
        metrics = {
            'pl_ytd': ['ytd', 'year to date', 'year-to-date'],
            'pl_mtd': ['mtd', 'month to date', 'month-to-date'],
            'pl_qtd': ['qtd', 'quarter to date', 'quarter-to-date'],
            'pl_dtd': ['dtd', 'day to date', 'day-to-date'],
        }
        
        for metric_key, keywords in metrics.items():
            for keyword in keywords:
                if keyword in query_lower:
                    return metric_key
        
        return None

    def _extract_n(self, query: str) -> Optional[int]:
        """
        Extract N for ranking queries (top N, bottom N).
        
        WHY NO HALLUCINATION:
        - Only extracts numbers explicitly mentioned
        - Returns None if no number found
        """
        query_lower = query.lower()
        
        # Look for "top N" or "bottom N" patterns
        top_pattern = re.compile(r'top\s+(\d+)', re.IGNORECASE)
        bottom_pattern = re.compile(r'bottom\s+(\d+)', re.IGNORECASE)
        
        match = top_pattern.search(query) or bottom_pattern.search(query)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                pass
        
        return None
