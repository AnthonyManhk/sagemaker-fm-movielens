#!/usr/bin/env python3
"""Command-line interface for the MovieLens Factorization Machines example.

Wraps the same steps as factorization_machines_movielens.ipynb (download,
preprocess, train, deploy, predict, cleanup) behind subcommands so the
pipeline can be run from a terminal instead of cell-by-cell in a notebook.
"""
import argparse
import csv
import io
import os
import sys
import zipfile

DATASET_URL = "http://files.grouplens.org/datasets/movielens/ml-100k.zip"
NUM_TRAIN_RATINGS = 90570
NUM_TEST_RATINGS = 9430


def log(step, message):
    print(f"[{step}] {message}", file=sys.stderr)


def cmd_download(args):
    import urllib.request

    zip_path = os.path.join(args.data_dir, "ml-100k.zip")
    os.makedirs(args.data_dir, exist_ok=True)

    if os.path.exists(zip_path) and not args.force:
        log("download", f"{zip_path} already exists, skipping (use --force to re-download)")
    else:
        log("download", f"fetching {DATASET_URL}")
        urllib.request.urlretrieve(DATASET_URL, zip_path)

    log("download", f"extracting to {args.data_dir}")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(args.data_dir)

    extracted_dir = os.path.join(args.data_dir, "ml-100k")
    base_path = os.path.join(extracted_dir, "ua.base")
    shuffled_path = os.path.join(extracted_dir, "ua.base.shuffled")
    log("download", "shuffling training rows into ua.base.shuffled")
    with open(base_path) as src:
        lines = src.readlines()
    import random

    random.shuffle(lines)
    with open(shuffled_path, "w") as dst:
        dst.writelines(lines)

    log("download", f"done: {extracted_dir}")


def _load_dataset(filename, num_lines, num_columns, num_users):
    import numpy as np
    from scipy.sparse import lil_matrix

    X = lil_matrix((num_lines, num_columns)).astype("float32")
    Y = []
    with open(filename) as f:
        for line, (user_id, movie_id, rating, _timestamp) in enumerate(csv.reader(f, delimiter="\t")):
            X[line, int(user_id) - 1] = 1
            X[line, num_users + int(movie_id) - 1] = 1
            Y.append(1 if int(rating) >= 4 else 0)
    return X, np.array(Y).astype("float32")


def cmd_preprocess(args):
    import pandas as pd
    import sagemaker.amazon.common as smac

    extracted_dir = os.path.join(args.data_dir, "ml-100k")
    base_path = os.path.join(extracted_dir, "ua.base.shuffled")
    test_path = os.path.join(extracted_dir, "ua.test")

    log("preprocess", f"reading {base_path}")
    data = pd.read_csv(base_path, sep="\t", header=None, names=["userid", "movieid", "rating", "timestamp"])
    num_users = data["userid"].max()
    num_movies = data["movieid"].max()
    num_features = num_users + num_movies
    log("preprocess", f"{num_users} users, {num_movies} movies, {num_features} features")

    log("preprocess", "building sparse train/test matrices")
    X_train, Y_train = _load_dataset(base_path, NUM_TRAIN_RATINGS, num_features, num_users)
    X_test, Y_test = _load_dataset(test_path, NUM_TEST_RATINGS, num_features, num_users)

    def write_protobuf(X, Y, key):
        buf = io.BytesIO()
        smac.write_spmatrix_to_sparse_tensor(buf, X, Y)
        buf.seek(0)
        if args.bucket:
            import boto3

            obj = f"{args.prefix}/{key}"
            boto3.resource("s3").Bucket(args.bucket).Object(obj).upload_fileobj(buf)
            return f"s3://{args.bucket}/{obj}"
        else:
            local_path = os.path.join(args.output_dir, key)
            os.makedirs(args.output_dir, exist_ok=True)
            with open(local_path, "wb") as f:
                f.write(buf.read())
            return local_path

    train_data = write_protobuf(X_train, Y_train, "train/train.protobuf")
    test_data = write_protobuf(X_test, Y_test, "test/test.protobuf")

    log("preprocess", f"train data: {train_data}")
    log("preprocess", f"test data: {test_data}")
    log("preprocess", f"feature_dim: {num_features}")
    print(f"train_data={train_data}")
    print(f"test_data={test_data}")
    print(f"feature_dim={num_features}")


def cmd_train(args):
    import boto3
    import sagemaker
    from sagemaker.amazon.amazon_estimator import get_image_uri

    role = args.role or sagemaker.get_execution_role()
    container = get_image_uri(boto3.Session().region_name, "factorization-machines")
    output_location = f"s3://{args.bucket}/{args.prefix}/output"

    log("train", f"container: {container}")
    log("train", f"output location: {output_location}")

    fm = sagemaker.estimator.Estimator(
        container,
        role,
        train_instance_count=args.instance_count,
        train_instance_type=args.instance_type,
        output_path=output_location,
        sagemaker_session=sagemaker.Session(),
    )
    fm.set_hyperparameters(
        feature_dim=args.feature_dim,
        predictor_type="binary_classifier",
        mini_batch_size=args.mini_batch_size,
        num_factors=args.num_factors,
        epochs=args.epochs,
    )

    log("train", f"starting training job with train={args.train_data}, test={args.test_data}")
    fm.fit({"train": args.train_data, "test": args.test_data})

    log("train", f"done: {fm.latest_training_job.name}")
    print(f"training_job_name={fm.latest_training_job.name}")
    print(f"model_data={fm.model_data}")


def cmd_deploy(args):
    import sagemaker

    log("deploy", f"deploying training job {args.training_job_name}")
    estimator = sagemaker.estimator.Estimator.attach(args.training_job_name)
    predictor = estimator.deploy(
        initial_instance_count=args.instance_count,
        instance_type=args.instance_type,
    )
    log("deploy", f"endpoint ready: {predictor.endpoint}")
    print(f"endpoint_name={predictor.endpoint}")


def cmd_predict(args):
    import json

    import boto3

    def fm_serializer(rows):
        return json.dumps({"instances": [{"features": row} for row in rows]})

    with open(args.input) as f:
        rows = json.load(f)

    runtime = boto3.client("sagemaker-runtime")
    response = runtime.invoke_endpoint(
        EndpointName=args.endpoint_name,
        ContentType="application/json",
        Body=fm_serializer(rows),
    )
    result = json.loads(response["Body"].read())
    for prediction in result["predictions"]:
        print(f"score={prediction['score']:.4f} predicted_label={prediction['predicted_label']}")


def cmd_delete_endpoint(args):
    import sagemaker

    log("delete-endpoint", f"deleting endpoint {args.endpoint_name}")
    sagemaker.Session().delete_endpoint(args.endpoint_name)
    log("delete-endpoint", "done")


def cmd_pipeline(args):
    log("pipeline", "step 1/4: download")
    cmd_download(args)
    log("pipeline", "step 2/4: preprocess")
    cmd_preprocess(args)
    log("pipeline", "run 'train' and 'deploy' next with the printed train_data/test_data/feature_dim values")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Run the MovieLens Factorization Machines example from the terminal."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p = subparsers.add_parser("download", help="download and unpack the ml-100k dataset")
    p.add_argument("--data-dir", default="data", help="directory to download/extract into (default: data)")
    p.add_argument("--force", action="store_true", help="re-download even if the zip already exists")
    p.set_defaults(func=cmd_download)

    p = subparsers.add_parser("preprocess", help="convert ua.base/ua.test into recordIO-protobuf")
    p.add_argument("--data-dir", default="data", help="directory containing ml-100k/ (default: data)")
    p.add_argument("--bucket", help="S3 bucket to upload protobuf files to")
    p.add_argument("--prefix", default="sagemaker/movielens", help="S3 key prefix (default: sagemaker/movielens)")
    p.add_argument("--output-dir", default="data/protobuf", help="local output dir if --bucket is not set")
    p.set_defaults(func=cmd_preprocess)

    p = subparsers.add_parser("train", help="train a SageMaker Factorization Machines model")
    p.add_argument("--train-data", required=True, help="S3 URI of the training protobuf data")
    p.add_argument("--test-data", required=True, help="S3 URI of the test protobuf data")
    p.add_argument("--bucket", required=True, help="S3 bucket for training output")
    p.add_argument("--prefix", default="sagemaker/movielens", help="S3 key prefix for training output")
    p.add_argument("--feature-dim", type=int, required=True, help="number of features (from preprocess output)")
    p.add_argument("--role", help="IAM role ARN (defaults to the notebook execution role)")
    p.add_argument("--instance-type", default="ml.c5.xlarge")
    p.add_argument("--instance-count", type=int, default=1)
    p.add_argument("--mini-batch-size", type=int, default=1000)
    p.add_argument("--num-factors", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.set_defaults(func=cmd_train)

    p = subparsers.add_parser("deploy", help="deploy a trained model behind a real-time endpoint")
    p.add_argument("--training-job-name", required=True, help="name of a completed training job")
    p.add_argument("--instance-type", default="ml.c5.xlarge")
    p.add_argument("--instance-count", type=int, default=1)
    p.set_defaults(func=cmd_deploy)

    p = subparsers.add_parser("predict", help="send instances to a deployed endpoint")
    p.add_argument("--endpoint-name", required=True)
    p.add_argument("--input", required=True, help="path to a JSON file containing a list of feature rows")
    p.set_defaults(func=cmd_predict)

    p = subparsers.add_parser("delete-endpoint", help="tear down a deployed endpoint")
    p.add_argument("--endpoint-name", required=True)
    p.set_defaults(func=cmd_delete_endpoint)

    p = subparsers.add_parser("pipeline", help="run download + preprocess (train/deploy require AWS resources)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--force", action="store_true")
    p.add_argument("--bucket", help="S3 bucket to upload protobuf files to")
    p.add_argument("--prefix", default="sagemaker/movielens")
    p.add_argument("--output-dir", default="data/protobuf")
    p.set_defaults(func=cmd_pipeline)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
