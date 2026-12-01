# Input: pages of GHCR package versions. Output: entries for manual review, not deletion.
.[]
| select(.metadata.package_type == "container")
| .metadata.container.tags as $tags
| select(($tags | type) == "array" and ($tags | length) > 0)
| select(all($tags[]; type == "string" and test("^candidate-[0-9]+$")))
| select((.updated_at | fromdateiso8601) < (now - 30 * 86400))
| {id, digest: .name, updated_at, tags: $tags}
