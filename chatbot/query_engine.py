"""
Query Engine: Executes deterministic pandas queries on CSV data.

This module performs all data retrieval and aggregation.
All answers come from pandas computations on the CSV files.

CRITICAL: 
- NEVER guesses missing values
- NEVER invents data
- Returns fallback message if required columns are missing
- All aggregations are deterministic
"""

import pandas as pd
from typing import Dict, Optional, List, Any
from pathlib import Path


class QueryEngine:
    """
    Query engine that executes pandas operations on CSV data.
    
    WHY NO HALLUCINATION:
    - Only uses columns that exist in CSV schema
    - No data imputation or guessing
    - Returns None/empty if data doesn't exist
    - All operations are deterministic pandas operations
    """
    
    def __init__(self, holdings_path: str, trades_path: str):
        """
        Initialize query engine with CSV file paths.
        
        Args:
            holdings_path: Path to holdings.csv
            trades_path: Path to trades.csv
        """
        self.holdings_path = Path(holdings_path)
        self.trades_path = Path(trades_path)
        
        # Load CSVs - validate columns exist
        self._load_and_validate_data()
    
    def _load_and_validate_data(self):
        """Load CSV files and validate required columns exist."""
        # Load holdings
        if not self.holdings_path.exists():
            raise FileNotFoundError(f"holdings.csv not found at {self.holdings_path}")
        
        self.holdings_df = pd.read_csv(self.holdings_path)
        
        # Validate holdings columns (from schema)
        required_holdings_cols = [
            'PortfolioName', 'AsOfDate', 'PL_YTD', 'PL_MTD', 'PL_QTD', 'PL_DTD'
        ]
        missing_cols = [col for col in required_holdings_cols if col not in self.holdings_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in holdings.csv: {missing_cols}")
        
        # Load trades
        if not self.trades_path.exists():
            raise FileNotFoundError(f"trades.csv not found at {self.trades_path}")
        
        self.trades_df = pd.read_csv(self.trades_path)
        
        # Validate trades columns (from schema)
        required_trades_cols = ['PortfolioName', 'TradeDate']
        missing_cols = [col for col in required_trades_cols if col not in self.trades_df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in trades.csv: {missing_cols}")
        
        # Store unique portfolio names for validation
        self.valid_portfolios = sorted(self.holdings_df['PortfolioName'].unique().tolist())
        
        # Create mapping for case-insensitive lookup
        self.portfolio_map = {p.lower(): p for p in self.valid_portfolios}
    
    def get_holdings_count(self, portfolio_name: Optional[str] = None) -> Optional[int]:
        """
        Get total number of holdings.
        
        WHY NO HALLUCINATION:
        - Uses exact column names from schema
        - Filters by PortfolioName if provided (exact match)
        - Returns None if portfolio doesn't exist
        - Counts total rows (holding records)
        
        Args:
            portfolio_name: Optional portfolio name to filter by
            
        Returns:
            Count of holdings or None if portfolio not found
        """
        df = self.holdings_df.copy()
        
        if portfolio_name:
            # Validate portfolio exists
            if portfolio_name not in self.valid_portfolios:
                return None
            
            df = df[df['PortfolioName'] == portfolio_name]
        
        # Count total rows (holding records)
        count = len(df)
        
        return int(count) if count > 0 else None
    
    def get_trades_count(self, portfolio_name: Optional[str] = None, year: Optional[int] = None) -> Optional[int]:
        """
        Get total number of trades.
        
        WHY NO HALLUCINATION:
        - Uses exact column names from schema
        - Filters by PortfolioName if provided (exact match)
        - Filters by year if provided (extracted from TradeDate)
        - Returns None if portfolio doesn't exist
        - Counts rows (each row is a trade)
        
        Args:
            portfolio_name: Optional portfolio name to filter by
            year: Optional year to filter by
            
        Returns:
            Count of trades or None if portfolio not found
        """
        df = self.trades_df.copy()
        
        if portfolio_name:
            # Normalize portfolio name to exact match from CSV
            portfolio_name = self._normalize_portfolio_name(portfolio_name)
            if portfolio_name is None:
                return None
            
            df = df[df['PortfolioName'] == portfolio_name]
        
        if year:
            # Parse TradeDate and extract year
            # Handle different date formats
            try:
                df['TradeDate'] = pd.to_datetime(df['TradeDate'], errors='coerce')
                df = df[df['TradeDate'].dt.year == year]
            except Exception:
                # If date parsing fails, return None (don't guess)
                return None
        
        count = len(df)
        return int(count) if count > 0 else 0
    
    def get_yearly_performance(self, portfolio_name: Optional[str] = None) -> Optional[Dict[str, float]]:
        """
        Get yearly performance comparison using PnL.
        
        WHY NO HALLUCINATION:
        - Uses PL_YTD from holdings.csv (year-to-date PnL)
        - Groups by year extracted from AsOfDate
        - Only uses data that exists in CSV
        - Returns None if portfolio doesn't exist
        
        Args:
            portfolio_name: Optional portfolio name to filter by
            
        Returns:
            Dictionary mapping year to PL_YTD sum, or None
        """
        df = self.holdings_df.copy()
        
        if portfolio_name:
            # Normalize portfolio name to exact match from CSV
            portfolio_name = self._normalize_portfolio_name(portfolio_name)
            if portfolio_name is None:
                return None
            
            df = df[df['PortfolioName'] == portfolio_name]
        
        # Extract year from AsOfDate
        try:
            df['AsOfDate'] = pd.to_datetime(df['AsOfDate'], errors='coerce')
            df = df.dropna(subset=['AsOfDate'])  # Remove rows with invalid dates
            df['Year'] = df['AsOfDate'].dt.year
        except Exception:
            # If date parsing fails, return None (don't guess)
            return None
        
        # Group by year and sum PL_YTD
        # Use the latest AsOfDate per year to get year-end values
        yearly_pnl = df.groupby('Year')['PL_YTD'].sum().to_dict()
        
        # Convert to regular dict with float values
        return {str(k): float(v) for k, v in yearly_pnl.items() if not pd.isna(v)}
    
    def get_pnl_summary(self, portfolio_name: Optional[str] = None, metric: Optional[str] = None) -> Optional[Dict[str, float]]:
        """
        Get portfolio-wise PnL summary.
        
        WHY NO HALLUCINATION:
        - Only uses columns that exist in schema (PL_YTD, PL_MTD, PL_QTD, PL_DTD)
        - Filters by PortfolioName if provided (exact match)
        - Returns None if portfolio doesn't exist
        - Returns None if metric column doesn't exist
        
        Args:
            portfolio_name: Optional portfolio name to filter by
            metric: Optional specific metric (pl_ytd, pl_mtd, pl_qtd, pl_dtd)
            
        Returns:
            Dictionary with PnL metrics, or None
        """
        df = self.holdings_df.copy()
        
        if portfolio_name:
            # Normalize portfolio name to exact match from CSV
            portfolio_name = self._normalize_portfolio_name(portfolio_name)
            if portfolio_name is None:
                return None
            
            df = df[df['PortfolioName'] == portfolio_name]
        
        # Map metric names to column names
        metric_map = {
            'pl_ytd': 'PL_YTD',
            'pl_mtd': 'PL_MTD',
            'pl_qtd': 'PL_QTD',
            'pl_dtd': 'PL_DTD',
        }
        
        # If specific metric requested, return only that
        if metric and metric.lower() in metric_map:
            col_name = metric_map[metric.lower()]
            if col_name not in df.columns:
                return None
            
            # Sum the metric for the portfolio(s)
            total = df[col_name].sum()
            if pd.isna(total):
                return None
            
            return {metric.upper(): float(total)}
        
        # Otherwise, return all metrics
        result = {}
        for metric_key, col_name in metric_map.items():
            if col_name in df.columns:
                total = df[col_name].sum()
                if not pd.isna(total):
                    result[metric_key.upper()] = float(total)
        
        return result if result else None
    
    def compare_funds_performance(self, year: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
        """
        Compare funds by yearly performance (PnL).
        
        WHY NO HALLUCINATION:
        - Uses PL_YTD from holdings.csv
        - Groups by PortfolioName and Year
        - Only uses data that exists in CSV
        - Returns sorted list of funds by performance
        
        Args:
            year: Optional year to filter by
            
        Returns:
            List of dictionaries with PortfolioName, Year, and PL_YTD, sorted by PL_YTD descending
        """
        df = self.holdings_df.copy()
        
        # Extract year from AsOfDate
        try:
            df['AsOfDate'] = pd.to_datetime(df['AsOfDate'], errors='coerce')
            df = df.dropna(subset=['AsOfDate'])  # Remove rows with invalid dates
            df['Year'] = df['AsOfDate'].dt.year
        except Exception:
            # If date parsing fails, return None (don't guess)
            return None
        
        # Filter by year if provided
        if year:
            df = df[df['Year'] == year]
        
        # Group by PortfolioName and Year, sum PL_YTD
        performance = df.groupby(['PortfolioName', 'Year'])['PL_YTD'].sum().reset_index()
        
        # Sort by PL_YTD descending (best performers first)
        performance = performance.sort_values('PL_YTD', ascending=False)
        
        # Convert to list of dictionaries
        result = performance.to_dict('records')
        
        # Convert to regular Python types
        return [
            {
                'PortfolioName': str(r['PortfolioName']),
                'Year': int(r['Year']),
                'PL_YTD': float(r['PL_YTD'])
            }
            for r in result
        ]
    
    def get_holdings_or_trades_count(self, portfolio_name: Optional[str] = None) -> Optional[Dict[str, int]]:
        """
        Get both holdings and trades counts.
        
        WHY NO HALLUCINATION:
        - Uses exact column names from schema
        - Filters by PortfolioName if provided (exact match)
        - Returns None if portfolio doesn't exist
        - Counts total rows for both holdings and trades
        
        Args:
            portfolio_name: Optional portfolio name to filter by
            
        Returns:
            Dictionary with 'holdings' and 'trades' counts, or None
        """
        holdings_count = self.get_holdings_count(portfolio_name)
        trades_count = self.get_trades_count(portfolio_name)
        
        if holdings_count is None and trades_count is None:
            return None
        
        result = {}
        if holdings_count is not None:
            result['holdings'] = holdings_count
        if trades_count is not None:
            result['trades'] = trades_count
        
        return result if result else None
    
    def get_best_fund(self, year: Optional[int] = None, metric: str = 'pl_ytd') -> Optional[Dict[str, Any]]:
        """
        Get the best performing fund (highest PnL).
        
        WHY NO HALLUCINATION:
        - Uses PL_YTD from holdings.csv (or specified metric)
        - Groups by PortfolioName and Year
        - Returns EXACTLY one fund (top 1)
        - Only uses data that exists in CSV
        
        Args:
            year: Optional year to filter by
            metric: Metric to use (default: pl_ytd)
            
        Returns:
            Dictionary with PortfolioName, Year, and metric value, or None
        """
        df = self.holdings_df.copy()
        
        # Map metric to column name
        metric_map = {
            'pl_ytd': 'PL_YTD',
            'pl_mtd': 'PL_MTD',
            'pl_qtd': 'PL_QTD',
            'pl_dtd': 'PL_DTD',
        }
        
        metric_col = metric_map.get(metric.lower(), 'PL_YTD')
        if metric_col not in df.columns:
            return None
        
        # Extract year from AsOfDate
        try:
            df['AsOfDate'] = pd.to_datetime(df['AsOfDate'], errors='coerce')
            df = df.dropna(subset=['AsOfDate'])
            df['Year'] = df['AsOfDate'].dt.year
        except Exception:
            return None
        
        # Filter by year if provided
        if year:
            df = df[df['Year'] == year]
        
        # Group by PortfolioName and Year, sum the metric
        performance = df.groupby(['PortfolioName', 'Year'])[metric_col].sum().reset_index()
        
        # Sort by metric descending and take top 1
        performance = performance.sort_values(metric_col, ascending=False)
        
        if len(performance) == 0:
            return None
        
        top_fund = performance.iloc[0]
        
        return {
            'PortfolioName': str(top_fund['PortfolioName']),
            'Year': int(top_fund['Year']),
            metric.upper(): float(top_fund[metric_col])
        }
    
    def get_worst_fund(self, year: Optional[int] = None, metric: str = 'pl_ytd') -> Optional[Dict[str, Any]]:
        """
        Get the worst performing fund (lowest PnL).
        
        WHY NO HALLUCINATION:
        - Uses PL_YTD from holdings.csv (or specified metric)
        - Groups by PortfolioName and Year
        - Returns EXACTLY one fund (bottom 1)
        - Only uses data that exists in CSV
        
        Args:
            year: Optional year to filter by
            metric: Metric to use (default: pl_ytd)
            
        Returns:
            Dictionary with PortfolioName, Year, and metric value, or None
        """
        df = self.holdings_df.copy()
        
        # Map metric to column name
        metric_map = {
            'pl_ytd': 'PL_YTD',
            'pl_mtd': 'PL_MTD',
            'pl_qtd': 'PL_QTD',
            'pl_dtd': 'PL_DTD',
        }
        
        metric_col = metric_map.get(metric.lower(), 'PL_YTD')
        if metric_col not in df.columns:
            return None
        
        # Extract year from AsOfDate
        try:
            df['AsOfDate'] = pd.to_datetime(df['AsOfDate'], errors='coerce')
            df = df.dropna(subset=['AsOfDate'])
            df['Year'] = df['AsOfDate'].dt.year
        except Exception:
            return None
        
        # Filter by year if provided
        if year:
            df = df[df['Year'] == year]
        
        # Group by PortfolioName and Year, sum the metric
        performance = df.groupby(['PortfolioName', 'Year'])[metric_col].sum().reset_index()
        
        # Sort by metric ascending and take bottom 1
        performance = performance.sort_values(metric_col, ascending=True)
        
        if len(performance) == 0:
            return None
        
        worst_fund = performance.iloc[0]
        
        return {
            'PortfolioName': str(worst_fund['PortfolioName']),
            'Year': int(worst_fund['Year']),
            metric.upper(): float(worst_fund[metric_col])
        }
    
    def get_ranking_funds(self, n: int = 1, year: Optional[int] = None, metric: str = 'pl_ytd') -> Optional[List[Dict[str, Any]]]:
        """
        Get top N performing funds ranked by PnL.
        
        WHY NO HALLUCINATION:
        - Uses PL_YTD from holdings.csv (or specified metric)
        - Groups by PortfolioName and Year
        - Returns exactly N funds (or fewer if not enough exist)
        - Only uses data that exists in CSV
        
        Args:
            n: Number of funds to return (default: 1)
            year: Optional year to filter by
            metric: Metric to use (default: pl_ytd)
            
        Returns:
            List of dictionaries with PortfolioName, Year, and metric value, sorted by metric descending
        """
        df = self.holdings_df.copy()
        
        # Map metric to column name
        metric_map = {
            'pl_ytd': 'PL_YTD',
            'pl_mtd': 'PL_MTD',
            'pl_qtd': 'PL_QTD',
            'pl_dtd': 'PL_DTD',
        }
        
        metric_col = metric_map.get(metric.lower(), 'PL_YTD')
        if metric_col not in df.columns:
            return None
        
        # Extract year from AsOfDate
        try:
            df['AsOfDate'] = pd.to_datetime(df['AsOfDate'], errors='coerce')
            df = df.dropna(subset=['AsOfDate'])
            df['Year'] = df['AsOfDate'].dt.year
        except Exception:
            return None
        
        # Filter by year if provided
        if year:
            df = df[df['Year'] == year]
        
        # Group by PortfolioName and Year, sum the metric
        performance = df.groupby(['PortfolioName', 'Year'])[metric_col].sum().reset_index()
        
        # Sort by metric descending and take top N
        performance = performance.sort_values(metric_col, ascending=False)
        
        # Take top N
        top_n = performance.head(n)
        
        if len(top_n) == 0:
            return None
        
        # Convert to list of dictionaries
        result = top_n.to_dict('records')
        
        return [
            {
                'PortfolioName': str(r['PortfolioName']),
                'Year': int(r['Year']),
                metric.upper(): float(r[metric_col])
            }
            for r in result
        ]
    
    def compare_funds(self, portfolio_names: List[str], year: Optional[int] = None, metric: str = 'pl_ytd') -> Optional[Dict[str, float]]:
        """
        Compare specific funds by PnL.
        
        WHY NO HALLUCINATION:
        - Uses PL_YTD from holdings.csv (or specified metric)
        - Filters by specified PortfolioNames
        - Returns one value per fund
        - Only uses data that exists in CSV
        
        Args:
            portfolio_names: List of portfolio names to compare (must be ≥ 2)
            year: Optional year to filter by
            metric: Metric to use (default: pl_ytd)
            
        Returns:
            Dictionary mapping PortfolioName to metric value, or None
        """
        if len(portfolio_names) < 2:
            return None
        
        df = self.holdings_df.copy()
        
        # Map metric to column name
        metric_map = {
            'pl_ytd': 'PL_YTD',
            'pl_mtd': 'PL_MTD',
            'pl_qtd': 'PL_QTD',
            'pl_dtd': 'PL_DTD',
        }
        
        metric_col = metric_map.get(metric.lower(), 'PL_YTD')
        if metric_col not in df.columns:
            return None
        
        # Normalize portfolio names
        normalized_names = []
        for pname in portfolio_names:
            normalized = self._normalize_portfolio_name(pname)
            if normalized:
                normalized_names.append(normalized)
        
        if len(normalized_names) < 2:
            return None
        
        # Filter by portfolio names
        df = df[df['PortfolioName'].isin(normalized_names)]
        
        # Extract year from AsOfDate
        try:
            df['AsOfDate'] = pd.to_datetime(df['AsOfDate'], errors='coerce')
            df = df.dropna(subset=['AsOfDate'])
            df['Year'] = df['AsOfDate'].dt.year
        except Exception:
            return None
        
        # Filter by year if provided
        if year:
            df = df[df['Year'] == year]
        
        # Group by PortfolioName and sum the metric
        comparison = df.groupby('PortfolioName')[metric_col].sum().to_dict()
        
        # Convert to regular dict with float values
        result = {str(k): float(v) for k, v in comparison.items() if not pd.isna(v)}
        
        return result if result else None
    
    def _normalize_portfolio_name(self, portfolio_name: str) -> Optional[str]:
        """
        Normalize portfolio name to exact match from CSV.
        
        WHY NO HALLUCINATION:
        - Only returns portfolio names that exist in CSV
        - Case-insensitive matching but returns exact case from CSV
        - Returns None if portfolio doesn't exist
        
        Args:
            portfolio_name: Portfolio name to normalize
            
        Returns:
            Exact portfolio name from CSV or None
        """
        if not portfolio_name:
            return None
        
        # Try exact match first
        if portfolio_name in self.valid_portfolios:
            return portfolio_name
        
        # Try case-insensitive match
        portfolio_lower = portfolio_name.lower()
        if portfolio_lower in self.portfolio_map:
            return self.portfolio_map[portfolio_lower]
        
        return None

