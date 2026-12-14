"""Exercise the simulator's camera/PWM boundary without perception code."""
import json
import socket
import unittest
from unittest.mock import patch

from simulator.control_link import ControlLink


class ControlLinkTests(unittest.TestCase):
    def setUp(self):
        self.link = ControlLink(0)
        self.client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.client.settimeout(1)
        self.address = self.link.socket.getsockname()
        self.addCleanup(self.link.close)
        self.addCleanup(self.client.close)

    def send(self, message):
        self.client.sendto(json.dumps(message).encode(), self.address)

    def receive(self):
        return json.loads(self.client.recvfrom(65535)[0])

    def test_camera_packet_and_external_reverse_pwm(self):
        self.send(dict(type='hello'))
        self.assertEqual(self.link.update({}, extra=dict(image_jpeg='frame')), (0., 0.))
        packet = self.receive()
        self.assertEqual(packet['type'], 'camera')
        self.assertEqual(packet['image_jpeg'], 'frame')
        self.assertNotIn('points', packet)
        self.send(dict(type='pwm', sequence=packet['sequence'], left=-.2, right=.4))
        self.assertEqual(self.link.update({}), (-.2, .4))
        self.receive()
        self.send(dict(type='stop'))
        self.assertEqual(self.link.update({}), (0., 0.))
        self.assertIsNone(self.link.peer)

    def test_stale_or_out_of_range_commands_do_not_drive(self):
        with patch('simulator.control_link.time.monotonic', return_value=10.):
            self.send(dict(type='hello'))
            self.link.update({})
            packet = self.receive()
            self.send(dict(type='pwm', sequence=packet['sequence'], left=2., right=.4))
            self.assertEqual(self.link.update({}), (0., 0.))
            packet = self.receive()
            self.send(dict(type='pwm', sequence=packet['sequence'], left=.2, right=.4))
            self.assertEqual(self.link.update({}), (.2, .4))
            self.receive()
        with patch('simulator.control_link.time.monotonic', return_value=10.3):
            self.assertEqual(self.link.update({}), (0., 0.))


if __name__ == '__main__':
    unittest.main()
