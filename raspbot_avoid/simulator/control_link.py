"""Simulator UDP boundary carrying camera frames and external normalized PWM."""
import json
import math
import socket
import time


class ControlLink:
    def __init__(self, port):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind(('127.0.0.1', port))
        except OSError:
            self.socket.close()
            raise
        self.socket.setblocking(False)
        self.peer = None
        self.sequence = 0
        self.pending = {}
        self.command = (0.0, 0.0)
        self.last_command = -math.inf
        self.accepted_sequence = -1

    def update(self, settings, extra=None, timestamp=None):
        now = time.monotonic()
        for _ in range(100):
            try:
                payload, peer = self.socket.recvfrom(65535)
            except BlockingIOError:
                break
            try:
                message = json.loads(payload)
                if not isinstance(message, dict):
                    continue
                if message.get('type') == 'hello':
                    if self.peer is None or now-self.last_command > .25:
                        self.peer = peer
                elif peer == self.peer and message.get('type') == 'stop':
                    self.command = (0.0, 0.0)
                    self.last_command = -math.inf
                    self.peer = None
                elif peer == self.peer and message.get('type') == 'pwm':
                    sequence = message['sequence']
                    sent = self.pending.get(sequence, -math.inf)
                    command = (float(message['left']), float(message['right']))
                    if (sequence > self.accepted_sequence and now-sent <= .25
                            and all(math.isfinite(v) and -1 <= v <= 1 for v in command)):
                        self.command = command
                        self.last_command = now
                        self.accepted_sequence = sequence
            except (ValueError, KeyError, TypeError):
                continue
        self.pending = {key: sent for key, sent in self.pending.items() if now-sent <= .25}
        if self.peer is not None:
            self.sequence += 1
            self.pending[self.sequence] = now if timestamp is None else timestamp
            packet = dict(type='camera', sequence=self.sequence, settings=settings)
            if extra:
                packet.update(extra)
            encoded = json.dumps(packet).encode()
            if len(encoded) > 65000:
                raise ValueError('Camera packet exceeds local UDP size limit')
            self.socket.sendto(encoded, self.peer)
        if now-self.last_command > .25:
            return 0.0, 0.0
        return self.command

    def close(self):
        self.socket.close()
