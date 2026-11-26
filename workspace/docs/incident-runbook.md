# Incident runbook

## Error codes

| Code | Meaning | First action |
| --- | --- | --- |
| E-1042 | Upstream timeout on the payments gateway | Check the gateway status page, then retry once |
| E-2077 | Rate limit exceeded for the search API | Back off for 60 seconds and retry with jitter |
| E-3310 | Certificate expired on the edge proxy | Rotate the certificate, then redeploy the proxy |

## Escalation

If an incident is still open after 30 minutes, page the on-call engineer.
Severity 1 incidents (customer data exposed, checkout down) are announced in
the #incidents channel within five minutes.

## Postmortems

Every Severity 1 incident needs a written postmortem within three working days.
The postmortem covers timeline, root cause, customer impact and follow-up
actions with owners and due dates.
