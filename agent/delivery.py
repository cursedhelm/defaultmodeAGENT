"""Durable delivery admission and explicit uncertain outcomes.

A transport send and a local SQLite commit cannot be atomic. A reserved key left
by interruption is uncertain and is never silently resent. This prevents an
automatic retry from duplicating an externally visible utterance.
"""
from __future__ import annotations
import asyncio
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sqlite3
from contextlib import closing
from interactions import DeliveryReceipt, Output, UnsupportedCapability


class DeliveryUncertain(RuntimeError):
    def __init__(self, receipt):
        self.receipt = receipt
        super().__init__(f'Delivery outcome uncertain; inspect before retrying key {receipt.idempotency_key}')


class DeliveryLedger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute('CREATE TABLE IF NOT EXISTS deliveries (key TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, status TEXT NOT NULL, receipt TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS origins (platform TEXT NOT NULL, message_id TEXT NOT NULL, source_platform TEXT NOT NULL, source_id TEXT NOT NULL, PRIMARY KEY(platform,message_id))')
            db.commit()

    def reserve(self, output):
        fingerprint = hashlib.sha256(json.dumps({**asdict(output), 'artifacts': [
            [a.filename, a.content_type, hashlib.sha256(a.data).hexdigest()] for a in output.artifacts]}, sort_keys=True).encode()).hexdigest()
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT fingerprint,status,receipt FROM deliveries WHERE key=?',(output.idempotency_key,)).fetchone()
            if row:
                db.commit()
                if row[0] != fingerprint:
                    raise ValueError('Idempotency key already belongs to a different output')
                if row[1] == 'sent':
                    value=json.loads(row[2])
                    value['message_ids']=tuple(value['message_ids'])
                    return DeliveryReceipt(**value)
                raise DeliveryUncertain(DeliveryReceipt(output.channel_id,status='uncertain',idempotency_key=output.idempotency_key))
            db.execute('INSERT INTO deliveries VALUES(?,?,?,NULL)', (output.idempotency_key,fingerprint,'pending'))
            db.commit()
        return None

    def complete(self, receipt):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.execute('UPDATE deliveries SET status=?,receipt=? WHERE key=?',
                (receipt.status,json.dumps(asdict(receipt)),receipt.idempotency_key))
            db.commit()

    def record_origin(self, receipt, source_platform, source_id):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            db.executemany('INSERT OR IGNORE INTO origins VALUES(?,?,?,?)',
                [(receipt.platform, mid, source_platform, source_id) for mid in receipt.message_ids])
            db.commit()

    def origin_for(self, platform, message_id):
        with closing(sqlite3.connect(self.path, timeout=30)) as db:
            return db.execute('SELECT source_platform,source_id FROM origins WHERE platform=? AND message_id=?',
                (platform,message_id)).fetchone()


async def deliver(runtime, adapter, output: Output):
    capabilities = getattr(adapter, 'capabilities', None)
    if output.artifacts and (capabilities is None or not capabilities.artifacts):
        raise UnsupportedCapability('Artifact delivery is unavailable')
    if output.visibility == 'private' and (capabilities is None or not capabilities.private_delivery):
        raise UnsupportedCapability('Private delivery is unavailable')
    ledger = getattr(runtime, 'delivery_ledger', None)
    if ledger and output.idempotency_key:
        cached = await asyncio.to_thread(ledger.reserve, output)
        if cached:
            return cached
    try:
        if hasattr(adapter, 'deliver'):
            receipt = await adapter.deliver(output)
        else:
            # Small legacy/test adapters: public text, no claimed remote IDs.
            sender = adapter.send_response if output.kind == 'utterance' else adapter.send
            await sender(output.channel_id, output.text)
            receipt = DeliveryReceipt(output.channel_id)
        receipt = replace(receipt, idempotency_key=output.idempotency_key)
        if ledger and output.idempotency_key:
            await asyncio.to_thread(ledger.complete,receipt)
        return receipt
    except BaseException as exc:
        if ledger and output.idempotency_key:
            receipt = DeliveryReceipt(output.channel_id,status='uncertain',idempotency_key=output.idempotency_key)
            await asyncio.shield(asyncio.to_thread(ledger.complete,receipt))
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise DeliveryUncertain(receipt) from exc
        raise
