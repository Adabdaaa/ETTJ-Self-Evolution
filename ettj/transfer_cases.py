"""Independent transfer suites with separate synthetic instances and published facts."""

import sqlite3

RENTAL_FACTS = """SQLite 设备租赁库。不使用采购库表名。业务范围是 region='R1'。
booking(region, code, project, hours) 是项目下的租赁需求，hours 是小时数。
branch(region, id, agency) 把网点连接到机构，agency 关联 agency(region,id,label,qualified)。
rate(region, booking, branch, edition, hourly) 是网点对需求的报价。
所有业务键按 region 隔离。机构 qualified=1 表示合格。有效报价 hourly > 0。
对每个需求和网点先过滤非正数，再取 edition 最大的报价。需求成本=有效时价乘 hours。
缺少合格有效报价的需求不计入成本，题目会单独询问缺报价的需求。
同一时价并列时按机构名称升序。"""


def fixture_rental(path, instance):
    tasks = []
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE booking(region TEXT, code TEXT, project TEXT, hours INTEGER, PRIMARY KEY(region, code));
        CREATE TABLE agency(region TEXT, id TEXT, label TEXT, qualified INTEGER, PRIMARY KEY(region, id));
        CREATE TABLE branch(region TEXT, id TEXT, agency TEXT, PRIMARY KEY(region, id));
        CREATE TABLE rate(region TEXT, booking TEXT, branch TEXT, edition INTEGER, hourly INTEGER,
                          PRIMARY KEY(region,booking,branch,edition));
        INSERT INTO agency VALUES ('R1','a','Amber',1),('R1','b','Birch',1),('R1','c','Cedar',0),
                                  ('R2','a','Elsewhere',1);
        INSERT INTO branch VALUES ('R1','x','a'),('R1','y','b'),('R1','z','c'),('R2','x','a');
        """)
        for project in range(5):
            batch = f"rental-{instance + project * 11}"
            totals, missing, names, spans = [], [], [], []
            for line in range(3 + (instance + project) % 3):
                order = f"booking-{instance * 10 + project * 11 + line}"
                hours = 1 + (instance + project + line * 2) % 7
                db.executemany("INSERT INTO booking VALUES (?,?,?,?)",
                               [("R1", order, batch, hours), ("R2", order, batch, 50)])
                eligible = []
                for index, branch in enumerate(("x", "y", "z")):
                    value = 30 + (instance + line * 13 + project * 7 + index * 9) % 40
                    missing_rate = (project + line + instance) % 6 == 0
                    values = (0, -1, 0) if missing_rate else (value + 4, value, 0)
                    db.executemany("INSERT INTO rate VALUES (?,?,?,?,?)",
                                   [("R1", order, branch, revision, cost)
                                    for revision, cost in enumerate(values, 1)])
                    if not missing_rate and branch in ("x", "y"):
                        eligible.append((value, ("Amber", "Birch")[index]))
                db.execute("INSERT INTO rate VALUES (?,?,?,?,?)", ("R2", order, "x", 20, 1))
                if not eligible:
                    missing.append(order)
                    continue
                value, name = min(eligible)
                totals.append(value * hours)
                names.append(name)
                spans.append(max(item[0] for item in eligible) - value)
            questions = [
                ("按每项最低合格有效时价租赁，能计费的需求合计多少元？", sum(totals)),
                ("按需求编号升序列出完全缺少合格报价的需求编号数组。", missing),
                ("按需求编号升序返回有合格报价的需求各自最低时价机构名称数组。", names),
                ("有合格报价的需求中，同一需求最高和最低合格有效时价的最大差额是多少？", max(spans)),
            ]
            tasks.extend((f"rental-{project + 1}-{i}", f"租赁项目 {batch}。{question}", answer)
                         for i, (question, answer) in enumerate(questions, 1))
    return tasks


def cross_task_cases(fixture):
    tasks = []
    with sqlite3.connect(fixture) as db:
        batches = db.execute("SELECT DISTINCT batch FROM inquiry WHERE tenant='main' ORDER BY batch")
        for index, (batch,) in enumerate(batches, 1):
            orders = db.execute(
                "SELECT id,qty,category FROM inquiry WHERE tenant='main' AND batch=? ORDER BY id", (batch,)
            ).fetchall()
            summaries = []
            for order, qty, category in orders:
                rows = db.execute("""
                    SELECT q.supplier_id, q.revision, q.amount
                    FROM quotes q JOIN supplier s ON s.tenant=q.tenant AND s.id=q.supplier_id
                    WHERE q.tenant='main' AND q.quote_id=? AND s.approved=1 AND q.amount>0
                    ORDER BY q.revision,q.supplier_id
                    """, (order,)).fetchall()
                first, latest = {}, {}
                for supplier, _, amount in rows:
                    first.setdefault(supplier, amount)
                    latest[supplier] = amount
                summaries.append((order, qty, category, first, latest))
            questions = [
                ("只看 steel 类别，按已核准供应商逐单最低价采购。从各供应商最早有效报价改为最新有效报价，成本减少多少元？",
                 sum(qty * (min(first.values())-min(last.values())) for _,qty,c,first,last in summaries if c=="steel")),
                ("找出各单最低的最新有效报价低于该单最低最早有效报价至少 15 元的询价单，按编号升序返回数组。只看已核准供应商。",
                 [order for order,_,_,first,last in summaries if min(first.values())-min(last.values())>=15]),
                ("按 steel、glass 顺序，分别给出有至少三家已核准供应商给出有效报价的需求数，返回数组。",
                 [sum(c == kind and len(last)>=3 for _,_,c,_,last in summaries) for kind in ("steel","glass")]),
                ("按询价单编号升序，返回去掉最低合格供应商后，每单最低采购成本增加多少元的数组。若没有备选，数组对应位置用 null。",
                 [qty*(amounts[1]-amounts[0]) if len(amounts)>1 else None
                  for _,qty,_,_,last in summaries for amounts in [sorted(last.values())]]),
                ("只比较已核准供应商，把每个供应商在本批所有最新有效报价的金额与自身最早有效报价相比。整批报价降幅合计是多少元？不按数量加权。",
                 sum(first[key]-last[key] for _,_,_,first,last in summaries for key in last)),
            ]
            tasks.extend((f"cross-{index}-{i}", f"批次 {batch}。{question}", answer)
                         for i,(question,answer) in enumerate(questions,1))
    return tasks
