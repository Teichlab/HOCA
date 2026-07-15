#!/usr/bin/env python3
from __future__ import annotations

import argparse
import pandas as pd

def main() -> int:
    ap = argparse.ArgumentParser(description='Merge multi-trait gene p-value tables by gene symbol.')
    ap.add_argument('--left', required=True)
    ap.add_argument('--right', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--merge-mode', choices=['intersection', 'union'], default='intersection')
    args = ap.parse_args()

    left = pd.read_csv(args.left, sep='\t')
    right = pd.read_csv(args.right, sep='\t')
    if left.columns[0] != 'GENE' or right.columns[0] != 'GENE':
        raise ValueError('Both inputs must have GENE as the first column')

    how = 'inner' if args.merge_mode == 'intersection' else 'outer'
    merged = left.merge(right, on='GENE', how=how)
    merged.to_csv(args.out, sep='\t', index=False)
    print(args.out)
    print(merged.shape)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
