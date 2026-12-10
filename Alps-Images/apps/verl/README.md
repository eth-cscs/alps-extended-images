# verl App Image

The image provides verl reinforcement-learning workloads on the CUDA base selected in [profile.env](profile.env).
Software versions and installation steps are defined in [Containerfile](Containerfile).

## Async CI benchmark

[tests/rl-async-benchmark.sh](tests/rl-async-benchmark.sh) runs the Ray-based asynchronous training benchmark configured in [ci.yaml](ci.yaml).
The head creates a job-scoped authentication token with mode `0600` before starting Ray.
Slurm broadcasts the token to node-local files with owner-only permissions before publishing the job-specific head address.
All Ray nodes and the training driver use token authentication through `RAY_AUTH_TOKEN_PATH` rather than inherited or home-directory credentials.
Each process removes its local token file when it exits.
After starting the head, [tests/wait_for_ray.py](tests/wait_for_ray.py) waits up to five minutes for all allocated nodes to register as alive before training starts.
It queries Ray's node API rather than parsing autoscaler CLI output, so an initially incomplete cluster does not abort the benchmark.
