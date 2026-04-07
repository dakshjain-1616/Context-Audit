"""
Reporter module for generating CSV heatmaps and dead-zone outputs.
"""

import csv
import os
from typing import List, Dict


def write_heatmap_csv(results: Dict, output_path: str) -> str:
    """
    Write token-level heatmap to CSV file.
    
    Args:
        results: Audit results from ContextAuditor
        output_path: Path to output CSV file
        
    Returns:
        Path to written file
    """
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Write header
        writer.writerow(['chunk_index', 'token_start', 'token_end', 'attention_score', 'status'])
        
        # Write each chunk's data
        chunk_size = 512  # tokens per chunk
        for chunk_score in results.get('chunk_scores', []):
            chunk_idx = chunk_score['chunk_index']
            token_start = chunk_idx * chunk_size
            token_end = token_start + chunk_size
            attention_score = chunk_score['attention_score']
            status = 'DEAD' if chunk_score['is_dead'] else 'ACTIVE'
            
            writer.writerow([chunk_idx, token_start, token_end, f"{attention_score:.4f}", status])
    
    return output_path


def write_dead_zones_report(results: Dict, output_path: str) -> str:
    """
    Write detailed dead zones report.
    
    Args:
        results: Audit results
        output_path: Path to output file
        
    Returns:
        Path to written file
    """
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("DEAD ZONES REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Total chunks: {results['total_chunks']}\n")
        f.write(f"Dead chunks: {results['dead_chunks']}\n")
        f.write(f"Utilization: {results['utilization_ratio'] * 100:.1f}%\n\n")
        
        if results['dead_zones']:
            f.write("Dead Zone Details:\n")
            f.write("-" * 50 + "\n")
            
            for zone in results['dead_zones']:
                f.write(f"Chunk {zone['chunk_index']}: bytes {zone['start_byte']}-{zone['end_byte']}\n")
                f.write(f"  Preview: {zone['content_preview']}\n\n")
        else:
            f.write("No dead zones detected.\n")
    
    return output_path


def print_summary_table(results: Dict) -> None:
    """
    Print a formatted summary table to stdout.
    
    Args:
        results: Audit results
    """
    print("\n" + "=" * 60)
    print("CONTEXT AUDIT SUMMARY")
    print("=" * 60)
    print(f"Total Tokens:      {results['total_tokens']}")
    print(f"Window Size:       {results['window_size']}")
    print(f"Total Chunks:      {results['total_chunks']}")
    print(f"Utilized Chunks:   {results['utilized_chunks']}")
    print(f"Dead Chunks:       {results['dead_chunks']}")
    print(f"Utilization:       {results['utilization_ratio'] * 100:.1f}%")
    print("=" * 60)
    
    if results['needs_trimming']:
        print("\n[!] Dead zones detected - trimming recommended")
        
        if results['dead_zones']:
            print("\nDead Zone Lines:")
            for zone in results['dead_zones']:
                print(f"  [DEAD] Chunk {zone['chunk_index']}: {zone['content_preview']}")
    else:
        print(f"\n100% utilized. No trimming needed.")
    
    print("=" * 60 + "\n")