# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
This script demonstrates how to use `exca` to run a MOABB benchmark.

It uses `exca.MapInfra` to parallelize the processing of each subject and cache the results.
The script defines a Pydantic model for the experiment configuration, which is the recommended
way to use `exca`.

To run the script:
    python run_moabb.py

The results will be cached in the `moabb_results` directory. Running the script
again will load the results from the cache instead of recomputing them.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Iterator

import exca as xk
import pydantic
from moabb.datasets import BNCI2014_001
from moabb.paradigms.motor_imagery import LeftRightImagery
from pyriemann.estimation import Covariances
from pyriemann.spatialfilters import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

# Configure logging to see exca's output
logging.basicConfig(level=logging.INFO)
log = logging.getLogger()


class MoabbBench(pydantic.BaseModel):
    """
    A Pydantic model to configure and run a MOABB benchmark using exca.
    """

    # --- MOABB Configuration ---
    # We use strings here to identify the dataset and paradigm.
    # This makes the configuration serializable.
    dataset: str = "BNCI2014_001"
    paradigm: str = "imagery"
    n_subjects: int = 4  # Use a small number of subjects for this example

    # --- Exca Configuration ---
    infra: xk.MapInfra = xk.MapInfra(
        folder="moabb_results",
        # Use 'local' to run in subprocesses. Use 'slurm' for a SLURM cluster.
        cluster="local",
        # Run up to 2 subjects in parallel.
        max_jobs=2,
        # Create a new job for each subject.
        min_samples_per_job=1,
    )

    @infra.apply(item_uid=lambda subject: str(subject))
    def process(self, subjects: List[int]) -> Iterator[Dict[str, Any]]:
        """
        Processes a list of subjects using a MOABB pipeline.

        This method is decorated with `@infra.apply`, which means its execution
        will be managed by the `exca.MapInfra` instance. `exca` will iterate
        over the `subjects` list, and for each subject, it will call this
        method's logic. The results are cached based on the `item_uid`.

        Args:
            subjects: A list of subject IDs to process.

        Yields:
            A dictionary containing the subject ID and the cross-validation score.
        """
        # This code will be executed on a worker (local or cluster) for each subject.
        log.info(f"Processing subjects: {subjects}")

        # We instantiate the MOABB objects inside the method, so they don't need
        # to be pickled and sent to the worker.
        paradigm = LeftRightImagery()
        dataset = BNCI2014_001()

        pipeline = make_pipeline(
            Covariances("oas"), CSP(nfilter=8), LDA()
        )

        for subject in subjects:
            log.info(f"Running analysis for subject {subject}")
            # Get the data for the subject
            X, y, metadata = paradigm.get_data(dataset=dataset, subjects=[subject])

            # Define the cross-validation strategy
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

            # Run cross-validation
            scores = cross_val_score(pipeline, X, y, cv=cv, scoring="roc_auc")

            # Yield the result for the subject
            result = {"subject": subject, "score": scores.mean()}
            log.info(f"Result for subject {subject}: {result}")
            yield result


def main():
    """
    Main function to run the MOABB benchmark.
    """
    # 1. Create the task configuration
    task = MoabbBench()

    # 2. Get the list of subjects from the dataset
    dataset = BNCI2014_001()
    subjects_to_process = dataset.subject_list[: task.n_subjects]
    log.info(f"Will process subjects: {subjects_to_process}")

    # 3. Run the processing by calling the decorated method
    # exca will handle the iteration, parallelization, and caching.
    # The result is an iterator.
    results_iterator = task.process(subjects_to_process)

    # 4. Collect and print the results
    results = list(results_iterator)

    print("\n--- Benchmark Results ---")
    for res in results:
        print(f"Subject {res['subject']}: {res['score']:.3f}")
    print("-------------------------")
    print(f"\nResults are cached in the '{task.infra.folder}' directory.")


if __name__ == "__main__":
    main()
