"""Reconstruct the 10 agent prompts and tabulate returned labels. Standard library only."""
import json
from collections import Counter
from pathlib import Path

examples = [
"My card never came in the mail => X",
"The cash machine kept my card => Y",
"I have misplaced my debit card => Z",
"I paid for lunch but the same transaction appears twice => W",
"The replacement still hasn't arrived => X",
"The ATM did not give the card back => Y",
"I can't find my card after my trip => Z",
"My train ticket was charged two times => W"]
queries = """1. Is it normal to wait ten days after ordering a new one?
2. I got the money but the slot stayed shut.
3. My wallet was in the cab when it drove away.
4. The cafe bill shows up as pending and completed.
5. The envelope came empty.
6. The branch is closed and my card is still inside the machine.
7. My card disappeared between the station and my house.
8. I only tapped once. Why are there two payments?
9. Maybe the postman lost it. Do I freeze it?
10. I left it at the cashpoint after withdrawing money.
11. Could someone have taken it from my letterbox?
12. I tried to withdraw once, got cash once, and my balance fell twice.
13. The replacement went to my old flat and I cannot locate it.
14. I walked away before collecting my plastic from the terminal.
15. I lost the card before I could even activate it.
16. There are two lines for a single order but one is greyed out."""
intro = "Classify each short banking message by analogy to these demonstrations. Use only X, Y, Z, W. Do not use tools. Return only a single space-separated line of 16 labels, one per query in order.\nDemonstrations:\n"
def order(bits):
    return [i ^ int(bits,2) for i in range(8)]
if __name__=="__main__":
    runs=json.loads(Path("pilot.json").read_text())
    first={}
    for k,values in runs.items():
        bits=k[:3]
        first.setdefault(bits,values.split())
        assert len(values.split())==16
        prompt=intro+"\n".join(examples[i] for i in order(bits))+"\nQueries:\n"+queries
        if k.endswith('a'): print(prompt)
    for bits in ["000","111"]:
        print("Rerun differences",bits,[i+1 for i,(a,b) in enumerate(zip(first[bits],runs[bits+"b"].split())) if a!=b])
    print("Any disagreement across eight first runs",[i+1 for i,x in enumerate(zip(*first.values())) if len(set(x))>1])
    def vote(keys):
        return [next((z for z,n in Counter(x).items() if n>2),None) for x in zip(*(first[k] for k in keys))]
    h=vote(['000','100','011','111'])
    p=vote(['000','011','101','110'])
    print('HALF',h,'PARITY',p)
    assert None not in h+p and h==p
