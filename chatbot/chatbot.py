"""
Main Chatbot: Orchestrates NLU, Query Engine, and Guardrails.

This is the main interface that:
1. Receives user queries
2. Extracts intent via NLU (with optional LLM)
3. Executes queries via Query Engine
4. Formats answers
5. Verifies answers via Guardrails
6. Performs final safety check

CRITICAL: All answers must come from CSV data only.
"""

from typing import Optional, Dict, Any
from .nlu import NLUEngine, ExtractedIntent, Intent
from .query_engine import QueryEngine
from .guardrails import Guardrails


class FinancialChatbot:
    """
    Closed-book financial chatbot that answers questions using only CSV data.
    
    WHY NO HALLUCINATION:
    - NLU only extracts entities from query text
    - Query Engine only uses pandas on CSV data
    - Guardrails verify answer source is CSV
    - Final safety check before returning answer
    - Fallback message if answer cannot be derived
    """
    
    def __init__(self, holdings_path: str, trades_path: str):
        """
        Initialize chatbot with CSV file paths.
        
        Args:
            holdings_path: Path to holdings.csv
            trades_path: Path to trades.csv
        """
        # Initialize query engine first to get valid portfolios
        self.query_engine = QueryEngine(holdings_path, trades_path)
        
        # Initialize NLU with valid portfolios (LLM is required)
        self.nlu = NLUEngine(self.query_engine.valid_portfolios)
        
        # Initialize guardrails
        self.guardrails = Guardrails()
    
    def process_query(self, query: str) -> str:
        """
        Process user query and return answer.
        
        WHY NO HALLUCINATION:
        - Intent extraction is deterministic
        - Query execution uses only CSV data
        - Answer formatting is factual
        - Guardrails verify answer source
        - Final safety check before returning
        - Returns fallback if answer cannot be derived
        
        Args:
            query: User's natural language query
            
        Returns:
            Answer string (factual, from CSV) or fallback message
        """
        # Step 1: Extract intent and entities
        extracted = self.nlu.extract_intent(query)
        
        # If no intent found, return fallback
        if not extracted.intent:
            return self.guardrails.enforce_fallback()
        
        # Step 2: Execute query based on intent
        query_result = self._execute_query(extracted)
        
        # Step 3: Format answer
        answer = self._format_answer(extracted, query_result)
        
        # Step 4: Final safety check (includes metric-explicit-in-query)
        if not self.guardrails.final_safety_check(extracted, query_result, answer, query):
            return self.guardrails.enforce_fallback()
        
        # Step 5: Sanitize answer
        answer = self.guardrails.sanitize_answer(answer)
        
        return answer
    
    def _execute_query(self, extracted: ExtractedIntent) -> Any:
        """
        Execute query based on extracted intent.
        
        WHY NO HALLUCINATION:
        - Only calls query engine methods
        - Query engine uses only CSV data
        - Returns None if data doesn't exist (no guessing)
        
        Args:
            extracted: ExtractedIntent with intent and entities
            
        Returns:
            Query result from query engine or None
        """
        intent = extracted.intent
        portfolio_names = extracted.portfolio_names
        year = extracted.year
        metric = extracted.metric or 'pl_ytd'
        n = extracted.n or 1
        
        if intent == Intent.COUNT_HOLDINGS:
            portfolio_name = portfolio_names[0] if portfolio_names else None
            return self.query_engine.get_holdings_count(portfolio_name)
        
        elif intent == Intent.COUNT_TRADES:
            portfolio_name = portfolio_names[0] if portfolio_names else None
            return self.query_engine.get_trades_count(portfolio_name, year)
        
        elif intent == Intent.SINGLE_FUND_PNL:
            portfolio_name = portfolio_names[0] if portfolio_names else None
            if not portfolio_name:
                return None
            return self.query_engine.get_pnl_summary(portfolio_name, metric)
        
        elif intent == Intent.YEARLY_FUND_PNL:
            portfolio_name = portfolio_names[0] if portfolio_names else None
            return self.query_engine.get_yearly_performance(portfolio_name)
        
        elif intent == Intent.BEST_FUND:
            return self.query_engine.get_best_fund(year, metric)
        
        elif intent == Intent.WORST_FUND:
            return self.query_engine.get_worst_fund(year, metric)
        
        elif intent == Intent.RANKING_FUNDS:
            return self.query_engine.get_ranking_funds(n, year, metric)
        
        elif intent == Intent.COMPARE_FUNDS:
            if len(portfolio_names) < 2:
                return None
            return self.query_engine.compare_funds(portfolio_names, year, metric)
        
        else:
            return None
    
    def _format_answer(self, extracted: ExtractedIntent, query_result: Any) -> str:
        """
        Format query result into answer string.
        
        WHY NO HALLUCINATION:
        - Only formats data from query_result
        - No explanations or insights
        - Short, factual, numeric when applicable
        - Returns fallback if query_result is None
        
        Args:
            extracted: ExtractedIntent with intent and entities
            query_result: Result from query engine
            
        Returns:
            Formatted answer string
        """
        # If no result, return fallback
        if query_result is None:
            return self.guardrails.enforce_fallback()
        
        intent = extracted.intent
        
        # Format based on intent
        if intent == Intent.COUNT_HOLDINGS:
            return f"{query_result}"
        
        elif intent == Intent.COUNT_TRADES:
            return f"{query_result}"
        
        elif intent == Intent.SINGLE_FUND_PNL:
            if isinstance(query_result, dict):
                # Format as metric: value pairs
                formatted = ", ".join([f"{k}: {v:.2f}" for k, v in query_result.items()])
                return formatted
            else:
                return self.guardrails.enforce_fallback()
        
        elif intent == Intent.YEARLY_FUND_PNL:
            if isinstance(query_result, dict):
                # Format as year: value pairs
                formatted = ", ".join([f"{k}: {v:.2f}" for k, v in query_result.items()])
                return formatted
            else:
                return self.guardrails.enforce_fallback()
        
        elif intent == Intent.BEST_FUND:
            if isinstance(query_result, dict) and 'PortfolioName' in query_result:
                fund_name = query_result.get('PortfolioName', 'Unknown')
                fund_year = query_result.get('Year', '')
                # Get the metric value (could be PL_YTD, PL_MTD, etc.)
                metric_value = None
                metric_name = None
                for key in query_result:
                    if key not in ['PortfolioName', 'Year']:
                        metric_value = query_result[key]
                        metric_name = key
                        break
                if metric_value is not None and metric_name:
                    return f"{fund_name} ({fund_year}): {metric_name} {metric_value:.2f}"
            return self.guardrails.enforce_fallback()
        
        elif intent == Intent.WORST_FUND:
            if isinstance(query_result, dict) and 'PortfolioName' in query_result:
                fund_name = query_result.get('PortfolioName', 'Unknown')
                fund_year = query_result.get('Year', '')
                # Get the metric value
                metric_value = None
                metric_name = None
                for key in query_result:
                    if key not in ['PortfolioName', 'Year']:
                        metric_value = query_result[key]
                        metric_name = key
                        break
                if metric_value is not None and metric_name:
                    return f"{fund_name} ({fund_year}): {metric_name} {metric_value:.2f}"
            return self.guardrails.enforce_fallback()
        
        elif intent == Intent.RANKING_FUNDS:
            if isinstance(query_result, list) and len(query_result) > 0:
                # Format as ranked list of funds with their performance
                formatted_parts = []
                for fund in query_result:
                    if not isinstance(fund, dict) or 'PortfolioName' not in fund:
                        continue
                    fund_name = fund.get('PortfolioName', 'Unknown')
                    fund_year = fund.get('Year', '')
                    # Get the metric value
                    metric_value = None
                    metric_name = None
                    for key in fund:
                        if key not in ['PortfolioName', 'Year']:
                            metric_value = fund[key]
                            metric_name = key
                            break
                    if metric_value is not None and metric_name:
                        formatted_parts.append(f"{fund_name} ({fund_year}): {metric_name} {metric_value:.2f}")
                if formatted_parts:
                    return ", ".join(formatted_parts)
            return self.guardrails.enforce_fallback()
        
        elif intent == Intent.COMPARE_FUNDS:
            if isinstance(query_result, dict):
                # Format as fund: value pairs
                formatted = ", ".join([f"{k}: {v:.2f}" for k, v in query_result.items()])
                return formatted
            else:
                return self.guardrails.enforce_fallback()
        
        else:
            return self.guardrails.enforce_fallback()
