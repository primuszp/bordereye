"""Translate exported predictions without rerunning an unchanged neural network."""
import argparse
import json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions', required=True)
    p.add_argument('--correction', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    with open(args.correction, encoding='utf-8') as stream:
        shifts = json.load(stream)['class_shift_xy_m']
    with open(args.predictions, encoding='utf-8') as src, open(args.out, 'x', encoding='utf-8') as dst:
        for line in src:
            row = json.loads(line)
            dx, dy = shifts[row['class']]
            row['cx'] += dx
            row['cy'] += dy
            dst.write(json.dumps(row) + '\n')


if __name__ == '__main__':
    main()
