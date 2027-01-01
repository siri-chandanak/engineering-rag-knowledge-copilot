## Secret rotation
Application secret rotation is scheduled every ninety days through the internal secret-management workflow.

Confirm dependent applications can retrieve a new credential before revoking the previous version. Record completion in the change management system.

## Access review
Privileged access review is performed monthly by the security and platform teams.

Review active role assignments and remove access that is no longer justified. Record the approver and retain an audit trail.

## Incident protocol
For a suspected credential leak, revoke the exposed credential, rotate dependent secrets, and open a security incident.

Coordinate with the response team to preserve useful investigation records. Limit distribution of any sensitive material during triage.

## Service accounts
Workload service accounts must use short-lived credentials and least-privilege IAM permissions.

Separate application identity from human identity. Review assigned privileges whenever the workload's responsibilities change.
