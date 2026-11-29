Put 2–4 Kubernetes manifests here (`*.yaml`) for the tier that matters most.
The checker parses them: valid YAML, `nvidia.com/gpu` must be a whole number, and a serving
manifest must have a readinessProbe that only passes once the model is loaded.
No starter manifests on purpose — write them from the lecture, not from a template.
