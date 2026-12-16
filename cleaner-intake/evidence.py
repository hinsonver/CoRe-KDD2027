"""Optional evidence diagnostics, using declared inputs rather than model assumptions."""
from collections import Counter, defaultdict

from score import norm


def candidates(entries, data):
    """Only explicitly supplied choices on scored errors can receive positions."""
    result = {}
    if not isinstance(entries, list):
        raise ValueError("candidates must be a list")
    for item in entries:
        if not isinstance(item, (list,tuple)) or len(item) != 3:
            raise ValueError("Expected [row key, column, ordered choices]")
        row, col, choices = item
        if (not isinstance(row,str) or not isinstance(col,str) or row not in data.dirty
                or row in data.skip or col not in data.columns or (row,col) in result
                or data.state(row,col) not in "UXR"):
            raise ValueError("Candidates need a unique scored error cell")
        if not isinstance(choices,list) or not choices or not all(isinstance(v,str) for v in choices):
            raise ValueError("Expected a nonempty list of candidate strings")
        values = tuple(map(norm,choices))
        if len(set(values)) != len(values):
            raise ValueError("Ambiguous candidate positions after normalization")
        result[row,col] = values
    return result


def _partition(scope, keys):
    if scope == "test":
        return [frozenset(keys)]
    if not isinstance(scope,list) or not scope:
        raise ValueError("visible must be 'test' or a partition of the scored rows")
    groups, seen = [], set()
    for group in scope:
        if not isinstance(group,list) or not group or not all(isinstance(k,str) for k in group):
            raise ValueError("Each visible group must be a nonempty list of row keys")
        block = frozenset(group)
        if len(block) != len(group) or seen.intersection(block):
            raise ValueError("Repeated visible row key")
        groups.append(block)
        seen.update(block)
    if seen != keys:
        raise ValueError("visible groups must cover exactly the scored rows")
    return groups


class PeerIndex:
    """Index raw join keys within a visibility group; never join on a corrected key."""
    def __init__(self, data, entity, visible):
        if not isinstance(entity,str) or entity not in data.columns:
            raise ValueError("entity must name a data column")
        self.data = data
        self.entity = entity
        self.groups = _partition(visible, data.dirty.keys() - data.skip)
        self.members = defaultdict(list)
        self.bucket = {}
        self.cache = {}
        for number, group in enumerate(self.groups):
            for i in group:
                key = data.dirty[i][entity]
                if key.strip():
                    self.bucket[i] = number, key
                    self.members[number,key].append(i)

    def inspect(self, row, col):
        """Exclude the target. Only majority screening uses even a damaged raw key."""
        if col == self.entity:
            return {"support":"target_key", "screen":"target_key"}
        data = self.data
        damaged = data.dirty[row][self.entity] != data.gold[row][self.entity]
        if row not in self.bucket:
            return {"support":"damaged_key" if damaged else "missing_key", "screen":"missing_key"}
        bucket = self.bucket[row]
        n = len(self.members[bucket]) - 1
        if (bucket,col) not in self.cache:
            counts = Counter(norm(data.dirty[k][col]) for k in self.members[bucket])
            self.cache[bucket,col] = counts, counts.most_common(2)
        counts, top = self.cache[bucket,col]
        own = norm(data.dirty[row][col])

        def votes(value):
            return counts[value] - (value == own)

        pred = data.pred.get((row,col))
        info = {"n":n}
        if damaged:
            info["support"] = "damaged_key"
        else:
            hits = votes(norm(data.gold[row][col]))
            info.update(gold_hits=hits, support="present" if hits else "absent")
        if pred is not None:
            # Removing one occurrence can only promote the runner-up.
            majority = next((v for v,_ in top if 2*votes(v) > n), None)
            info["output_hits"] = votes(pred)
            if not n:
                info["screen"] = "no_peer"
            elif majority is None:
                info["screen"] = "no_majority"
            else:
                info["screen"] = "agree" if pred == majority else "conflict"
        return info


def paired_peers(left, right, a, b, rows, columns):
    if not any({"entity","visible"} & side.keys() for side in (left,right)):
        return None, None
    if not all({"entity","visible"} <= side.keys() for side in (left,right)):
        raise ValueError("Both sides require entity and visible for peer analysis")
    x = PeerIndex(a,left["entity"],left["visible"])
    y = PeerIndex(b,right["entity"],right["visible"])
    if columns[x.entity] != y.entity:
        raise ValueError("Entity columns do not correspond")
    if {frozenset(rows[i] for i in g) for g in x.groups} != set(y.groups):
        raise ValueError("Different visible groups")
    return x,y


class Evidence:
    def __init__(self, side, data, peers, result):
        self.data, self.peers, self.result = data, peers, result
        self.choices = candidates(side.get("candidates",[]), data)
        if peers is not None:
            result["entity"] = peers.entity
            result["visible_groups"] = len(peers.groups)
            result["coverage"] = dict.fromkeys(("present","absent","target_key","damaged_key","missing_key"),0)
            result["screen"] = dict.fromkeys(("agree","conflict","no_peer","no_majority","target_key","missing_key"),0)

    def annotate(self, cell):
        row,col,state = cell["key"],cell["column"],cell["state"]
        options = self.choices.get((row,col))
        if options:
            pred = self.data.pred.get((row,col))
            position = "unchanged" if pred is None else "outside"
            if pred in options:
                position = options.index(pred)+1
            cell["choice"] = dict(position=position, reference_in_list=norm(self.data.gold[row][col]) in options)
        if self.peers is not None:
            info = self.peers.inspect(row,col)
            if state in "UXR":
                self.result["coverage"][info["support"]] += 1
            if state in "XRM":
                self.result["screen"][info["screen"]] += 1
            else:
                info.pop("screen",None)
            cell["peers"] = info
        return options
