import argparse

from ptq_interlayer.backend import Backend
from ptq_interlayer.config import ExperimentConfig
from ptq_interlayer.runner import run_experiment


def create_parser():
    parser = argparse.ArgumentParser(prog='ptq-exp')
    subparsers = parser.add_subparsers(dest='command', required=True)
    run = subparsers.add_parser('run', help='Run an experiment matrix.')
    run.add_argument('--config', required=True)
    run.add_argument('--force', action='store_true')
    run.add_argument('--dry-run', action='store_true')
    return parser


def main(argv=None):
    args = create_parser().parse_args(argv)
    config = ExperimentConfig.load(args.config)
    backend = Backend()
    run_experiment(config, backend, force=args.force, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
