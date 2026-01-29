#!/usr/bin/env python3
"""
Main entry point for the financial chatbot.

This script provides a command-line interface to the chatbot.
"""

import sys
from pathlib import Path
from chatbot.chatbot import FinancialChatbot


def main():
    """Main entry point for chatbot CLI."""
    # Get CSV file paths
    script_dir = Path(__file__).parent
    holdings_path = script_dir / "holdings.csv"
    trades_path = script_dir / "trades.csv"
    
    # Initialize chatbot
    try:
        chatbot = FinancialChatbot(str(holdings_path), str(trades_path))
    except Exception as e:
        print(f"Error initializing chatbot: {e}", file=sys.stderr)
        sys.exit(1)
    
    # Interactive mode
    print("Financial Chatbot - Closed Book Mode")
    print("Type 'quit' or 'exit' to exit")
    print("=" * 50)
    
    while True:
        try:
            query = input("\nQuery: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                break
            
            if not query:
                continue
            
            # Process query
            answer = chatbot.process_query(query)
            print(f"Answer: {answer}")
        
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}", file=sys.stderr)
            print("Sorry can not find the answer")


if __name__ == "__main__":
    main()

