# Derived from FD-Bench and modified for Korean benchmark use on 2026-08-13.
# Licensed under LICENSE.txt.

from __future__ import annotations
import argparse
import json
from korean_benchmark.benchmark.core_metrics import evaluate_core_metrics
from korean_benchmark.common.logging_utils import configure_logging
from korean_benchmark.common.paths import BENCHMARK_LOG_DIR, resolve_project_path

def build_parser():
    parser = argparse.ArgumentParser(description = 'Run lightweight FD-Bench-style core timing/interruption metrics for Korean runtime results.')
    parser.add_argument('--input-data', required = True, help = 'Data_name.txt or runtime_results.jsonl')
    parser.add_argument('--ground-truth', required = True, help = 'Korean output_all.jsonl ground truth')
    parser.add_argument('--model-name', default = 'Freeze-omni')
    parser.add_argument('--output-dir', required = True)
    parser.add_argument('--log-file', default = str(BENCHMARK_LOG_DIR / 'run_core_fdbench_metrics_ko.log'))
    return parser


def main():
    args = build_parser().parse_args()
    logger = configure_logging('run_core_fdbench_metrics_ko', log_file = args.log_file)
    input_data = resolve_project_path(args.input_data)
    ground_truth = resolve_project_path(args.ground_truth)
    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents = True, exist_ok = True)
    result = evaluate_core_metrics(input_data, ground_truth, model_name = args.model_name)
    scores_path = output_dir / 'metrics.scores.json'
    metrics_path = output_dir / 'metrics.summary.json'
    vad_marks_path = output_dir / 'vad_marks.json'
    scores_path.write_text(json.dumps(result['scores'], ensure_ascii = False, indent = 2) + '\n', encoding = 'utf-8')
    metrics_path.write_text(json.dumps({
        'input_data': result['input_data'],
        'ground_truth': result['ground_truth'],
        'model_name': result['model_name'],
        'metrics': result['metrics'],
        'join_counts': result['join_counts'],
        'aggregate_counts': result['aggregate_counts'],
        'interruption_counts': result['interruption_counts'],
        'text_alignment_counts': result['text_alignment_counts'] }, ensure_ascii = False, indent = 2) + '\n', encoding = 'utf-8')
    vad_marks_path.write_text(json.dumps(result['vad_marks'], ensure_ascii = False, indent = 2) + '\n', encoding = 'utf-8')
    logger.info('core fdbench metrics finished input=%s ground_truth=%s output_dir=%s', input_data, ground_truth, output_dir)
    print(str(scores_path))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
