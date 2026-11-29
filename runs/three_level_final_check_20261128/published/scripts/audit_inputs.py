"""Check real Final input construction without sending any request or making predictions."""
import json
import run_final as m

class Captured(BaseException):pass
class Capture:
    def generate(self,messages,*args):
        self.messages=messages
        raise Captured()

def main():
    selected,_=m.freeze()
    old=[x.LEVELS for x in (m.agent_module,m.perception,m.state)]
    backend=Capture();agent=m.ActiveAgent(backend,None,None,selected[0][1]);checks=[]
    try:
        for t,_ in selected:
            captures=[]
            for three in [False,True]:
                for mod,levels in zip((m.agent_module,m.perception,m.state),old):mod.LEVELS=m.THREE if three else levels
                try:m.resample_final(agent,t,t['memory'],1)
                except Captured:pass
                captures.append(backend.messages)
            first,second=captures
            payloads=[json.loads(x[-1]['content'][-1]['text']) for x in captures]
            assert payloads[0].pop('levels')==old[0] and payloads[1].pop('levels')==m.THREE
            assert payloads[0]==payloads[1] and 'scoring_feedback' not in payloads[0]
            assert not set(payloads[0])&{'labels','labels_raw','final','human_winner'}
            assert first[-1]['content'][:-1]==second[-1]['content'][:-1]
            def expand(value):
                if value==m.THREE:return old[0]
                if isinstance(value,dict):return {k:expand(v) for k,v in value.items()}
                if isinstance(value,list):return [expand(v) for v in value]
                return value
            assert first[0]['output_schema']==expand(second[0]['output_schema'])
            checks.append(dict(sample_id=t['sample_id'],payload_equal_except_levels=True,schema_equal_except_levels=True,no_scoring_feedback=True))
    finally:
        for mod,levels in zip((m.agent_module,m.perception,m.state),old):mod.LEVELS=levels
    m.dump(m.OUT/'input_audit.json',dict(network_calls=0,checks=checks))
    print('All six Final payloads and schemas differ only in LEVELS; zero network calls.')
if __name__=='__main__':main()
