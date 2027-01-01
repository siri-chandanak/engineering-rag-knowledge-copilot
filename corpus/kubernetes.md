## Pod scheduling
For pending Kubernetes pods with insufficient CPU, inspect the scheduler events and compare requested CPU against allocatable node CPU.

Check whether the namespace has resource quotas or pod affinity constraints. Record the pod name, namespace, and node pool before escalating.

## Crash loops
For Kubernetes CrashLoopBackOff, collect the previous container logs using kubectl logs --previous before restarting the workload.

A restart can erase useful diagnostic context. Check termination reason, exit code, and recent configuration changes to distinguish application errors from infrastructure failures.

## Health probes
The Kubernetes readiness probe removes an unhealthy pod from service endpoints without restarting the container.

Use a separate liveness check to detect a stuck process. Validate endpoint membership during upgrades and record the observed probe status.

## Rollbacks
For a failed Kubernetes Deployment rollout, verify the previous revision and run kubectl rollout undo deployment before monitoring readiness.

Before intervention, capture the deployment history and current replica status. Escalate if the previous revision is not healthy.
