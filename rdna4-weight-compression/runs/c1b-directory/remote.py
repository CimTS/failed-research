import http.client, hashlib,json,os,ssl,time
from pathlib import Path
from urllib.parse import urljoin,urlsplit
from datetime import datetime,timezone

def read(path):
    return json.loads(Path(path).read_text())

class Ranges:
    def __init__(self, config, bucket, remaining):
        self.cfg=config
        self.bucket=bucket
        self.remaining=remaining
        self.log=Path("ranges.jsonl")
        self.deadline=datetime.fromisoformat(config["deadline"]).timestamp()
    def fetch(self,start,end,path):
        n=end-start
        assert 0<=start<end<=self.cfg["size"] and n<=self.remaining
        url=self.cfg["url"]+f"?download=true&byte_range={start}-{end-1}"
        want=f"bytes={start}-{end-1}"
        for redirects in range(6):
            u=urlsplit(url)
            host=u.hostname or ""
            assert u.scheme=="https" and (host=="huggingface.co" or host.endswith((".huggingface.co",".hf.co")))
            conn=http.client.HTTPSConnection(host,timeout=max(.1,min(12,self.deadline-time.time())))
            row={"host":host,"range":[start,end],"bucket":self.bucket,"bytes":0,"time":time.time()}
            try:
                conn.request("GET",u.path+("?"+u.query if u.query else ""),headers={"Range":want,"Accept-Encoding":"identity","User-Agent":"cpu-c1b-feasibility/1"})
                r=conn.getresponse()
                row.update(status=r.status,content_range=r.getheader("Content-Range"),length=r.getheader("Content-Length"),etag=r.getheader("ETag"),linked_etag=r.getheader("X-Linked-ETag"),repo_commit=r.getheader("X-Repo-Commit"))
                if row["repo_commit"] and row["repo_commit"]!=self.cfg["revision"]:
                    raise ValueError("publisher revision mismatch")
                if row["linked_etag"] and row["linked_etag"].strip('"')!=self.cfg["publisher_sha256"]:
                    raise ValueError("publisher linked digest mismatch")
                if r.status in (301,302,303,307,308):
                    url=urljoin(url,r.getheader("Location"))
                    continue
                if r.status!=206 or row["content_range"]!=f"bytes {start}-{end-1}/{self.cfg['size']}" or (row["length"] is not None and int(row["length"])!=n) or r.getheader("Content-Encoding","identity")!="identity":
                    raise ValueError(f"range not verified: HTTP {r.status}, Content-Range {row['content_range']}, length {row['length']}")
                digest=hashlib.sha256()
                with Path(path).open("ab") as f:
                    while row["bytes"]<n:
                        data=r.read1(min(65536,n-row["bytes"]))
                        if not data: raise ValueError("truncated range")
                        f.write(data)
                        row["bytes"]+=len(data)
                        self.remaining-=len(data)
                        digest.update(data)
                row["sha256"]=digest.hexdigest()
                return
            except Exception as exc:
                row["error"]=str(exc)
                raise
            finally:
                conn.close()
                with self.log.open("a") as f: f.write(json.dumps(row)+"\n")
        raise ValueError("redirect chain incomplete")
