"""
CLI entrypoint for context-audit tool.
Usage:
    python main.py --prompt-file context.md --window 4096
    python main.py  # reads from stdin
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from auditor import ContextAuditor
from reporter import write_heatmap_csv, write_dead_zones_report, print_summary_table


def main():
    parser = argparse.ArgumentParser(
        description='Context-Inflation Auditor - Analyze prompt context utilization'
    )
    parser.add_argument('--prompt-file', type=str, help='Path to prompt file to analyze')
    parser.add_argument('--window', type=int, default=4096, help='Attention window size in tokens (default: 4096)')
    parser.add_argument('--output', type=str, default='audit_output', help='Output directory for reports (default: audit_output)')
    
    args = parser.parse_args()
    
    if args.prompt_file:
        if not os.path.exists(args.prompt_file):
            print(f"Error: File '{args.prompt_file}' not found")
            sys.exit(1)
        with open(args.prompt_file, 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        print("Reading from stdin... (press Ctrl+D when done)")
        text = sys.stdin.read()
    
    if not text.strip():
        print("Error: No input text provided")
        sys.exit(1)
    
    auditor = ContextAuditor(window_size=args.window)
    results = auditor.audit(text)
    
    print_summary_table(results)
    
    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)
    
    heatmap_path = os.path.join(output_dir, 'heatmap.csv')
    write_heatmap_csv(results, heatmap_path)
    print(f"Heatmap written to: {heatmap_path}")
    
    dead_zones_path = os.path.join(output_dir, 'dead_zones.txt')
    write_dead_zones_report(results, dead_zones_path)
    print(f"Dead zones report written to: {dead_zones_path}")


if __name__ == '__main__':
    main()
