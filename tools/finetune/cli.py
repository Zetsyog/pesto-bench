"""Entry point of the finetune script."""

import logging
import signal
import sys

from .experiment import FTExperiment
from .options import FTOptions
from .results import write_outputs
from .workdir import remove_all_workdirs

logger = logging.getLogger("finetune")

LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _on_sigterm(_signum, _frame):
    # handled like Ctrl-C: outputs are written and work dirs removed
    raise KeyboardInterrupt


def main():
    """Main entry point for the finetune script."""
    signal.signal(signal.SIGTERM, _on_sigterm)
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATEFMT,
        handlers=[logging.StreamHandler(sys.stderr)],
    )
    options = FTOptions()
    options.parse()
    if options.log_output:
        handler = logging.FileHandler(
            filename=options.log_output, mode="a", encoding="utf-8"
        )
        handler.setLevel(logging.INFO)
        handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
        logging.getLogger("").addHandler(handler)

    logger.info("Starting finetune script...")

    options.dump()

    experiment = FTExperiment(top_n=options.top_n_runs)

    logger.info("Starting experiment...")
    try:
        experiment.start(options)
    except KeyboardInterrupt:
        # the running benchmark got SIGINT too; stop here and keep what we have
        logger.warning("Experiment interrupted by user. Stopping...")
        experiment.results.interrupted = True
    except Exception:
        experiment.results.interrupted = True
        raise
    finally:
        remove_all_workdirs()
        write_outputs(experiment.results, options)

    logger.info("finetune done.")
    if experiment.results.interrupted:
        sys.exit(130)
