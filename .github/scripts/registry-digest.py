"""Print the release index digest, or nothing for a registry-confirmed missing manifest."""

import base64
import hashlib
import json
import os
import re
import sys
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener

ACCEPT = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)


class NoRedirect(HTTPRedirectHandler):
    # Neither a manifest nor a token exchange requires following a credentialed redirect.
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def resolve(ref: str) -> str:
    host, _, path = ref.partition("/")
    repo, sep, target = path.partition("@") if "@" in path else path.rpartition(":")
    if not (
        re.fullmatch(r"[a-z0-9]+(?:[._-]+[a-z0-9]+)*(?:/[a-z0-9]+(?:[._-]+[a-z0-9]+)*)*", repo)
        and (
            (sep == "@" and re.fullmatch(r"sha256:[0-9a-f]{64}", target))
            or (sep == ":" and re.fullmatch(r"[\w][\w.-]{0,127}", target, re.ASCII))
        )
    ):
        raise ValueError(f"expected a tagged or digest-qualified image: {ref}")
    opener = build_opener(NoRedirect())
    headers = {"Accept": ACCEPT}
    if host == "ghcr.io":
        origin = "https://ghcr.io"
        query = urlencode({"service": host, "scope": f"repository:{repo}:pull"})
        credentials = f"{os.environ['GITHUB_ACTOR']}:{os.environ['GH_TOKEN']}".encode()
        auth = "Basic " + base64.b64encode(credentials).decode("ascii")
        req = Request(f"{origin}/token?{query}", headers={"Authorization": auth})
        with opener.open(req, timeout=30) as response:
            headers["Authorization"] = "Bearer " + json.load(response)["token"]
    elif re.fullmatch(r"127\.0\.0\.1:[0-9]+", host):
        origin = "http://" + host  # Credential-free release rehearsal.
    else:
        raise ValueError(f"unsupported release registry: {host}")

    req = Request(f"{origin}/v2/{repo}/manifests/{target}", headers=headers)
    try:
        response = opener.open(req, timeout=30)
    except HTTPError as exc:
        with exc:
            if exc.code == 404:
                errors = json.load(exc)["errors"]
                if (
                    isinstance(errors, list)
                    and errors
                    and all(
                        error["code"] in ("MANIFEST_UNKNOWN", "NAME_UNKNOWN") for error in errors
                    )
                ):
                    return ""
            raise
    with response:
        digest = "sha256:" + hashlib.sha256(response.read()).hexdigest()
        if response.status != 200 or response.headers.get("Docker-Content-Digest") != digest:
            raise ValueError(f"invalid manifest digest for {ref}")
        return digest


if __name__ == "__main__":
    try:
        digest = resolve(sys.argv[1])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        sys.exit(f"Cannot resolve {sys.argv[1]}: {exc}")
    if digest:
        print(digest)
