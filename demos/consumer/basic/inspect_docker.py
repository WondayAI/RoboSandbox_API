"""Start a compatible image, inspect a task, then release the container."""

import argparse

from robosandbox_api import DockerConfig, open_docker

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--task")
    args = parser.parse_args()

    with open_docker(DockerConfig(image=args.image)) as env:
        tasks = env.capabilities()["task_ids"]
        print("Tasks", tasks)
        task = args.task or tasks[0]
        print("Task description", env.describe_task(task))
