# sagemaker-fm-movielens

Amazon SageMaker Factorization Machines example: build a movie recommender
from the MovieLens ml-100k dataset. See
`factorization_machines_movielens.ipynb` for the walkthrough notebook, or use
`cli.py` to run the same steps from a terminal.

## CLI usage

```
pip install -r requirements.txt

# download + unzip the dataset, shuffle the training split
python cli.py download --data-dir data

# convert ua.base/ua.test into recordIO-protobuf, upload to S3
python cli.py preprocess --data-dir data --bucket <your-bucket>
# -> prints train_data, test_data, feature_dim for the next step

# train a Factorization Machines model on SageMaker
python cli.py train --bucket <your-bucket> \
    --train-data s3://<your-bucket>/sagemaker/movielens/train/train.protobuf \
    --test-data s3://<your-bucket>/sagemaker/movielens/test/test.protobuf \
    --feature-dim 2625

# deploy the trained model behind a real-time endpoint
python cli.py deploy --training-job-name <job-name-from-train>

# send predictions (input.json is a JSON list of feature-vector rows)
python cli.py predict --endpoint-name <endpoint-name> --input input.json

# clean up
python cli.py delete-endpoint --endpoint-name <endpoint-name>
```

Run `python cli.py <command> --help` for the full list of options on any
subcommand. `train` and `deploy` require AWS credentials with SageMaker
permissions and run against real AWS resources.
