"""Display calculation records in the current Supplemental Material's table order."""
import argparse
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    records=json.loads((ROOT/'paper_records.json').read_text(encoding='utf8'))
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table',choices=records,nargs='?')
    args=parser.parse_args()
    if args.table:
        row=records[args.table]
        if row['label'] in ('kerrz','kerracc','pole'):
            from third_order_kerr.table_readouts import lines
            print(f"{args.table}  {row['title']}")
            print(*lines(ROOT,row['label']),sep='\n')
        elif row['readout']:print((ROOT/row['readout']).read_text(encoding='utf8').rstrip())
        else:print(f"{args.table}  {row['title']}\nCalculation source: {row['record']}")
    else:
        for num,r in records.items():print(num,r['title'],r['readout'] or r['record'],sep='  ')

if __name__=='__main__':main()
