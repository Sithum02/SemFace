# coding: utf-8
# Adapted from the team's fomm_conference app (D:\FYP\FOMM\fomm_conference).
"""
One WebRTC connection to one remote participant.

No RTP media sections are negotiated at all — everything rides three out-of-band
(pre-negotiated) SCTP DataChannels with fixed stream ids, so both ends agree on
the layout without DCEP round-trips:

  id 1  ctrl    reliable, ordered      JSON control messages
  id 2  blob    reliable, ordered      the reference-frame set (several JPEGs)
  id 3  motion  unreliable, unordered  SemanticCode packets ('S') or bundles of
                                       several ('Q' or 'R', semface/code/bundle.py),
                                       drop on loss; and, in calls without
                                       translation, the voice ('O', voice_p2p.py)

If the direct link cannot be made (a firewall or antivirus that drops UDP between
the laptops, client isolation, a DTLS stall), the same three channels are carried
through the signaling server's websocket instead (TCP, via the host): see
NeuralPeer.use_relay. Both sides switch together.

Voice goes through the relay server as Opus (audio_relay.py) when it is to be
translated. Without translation (--voice-path p2p, since 15 Dec 2026) it rides the
motion channel as 'O' messages (voice_p2p.py), next to the face codes it goes
with. The motion channel is deliberately lossy: retransmitting a 50 ms-old pose
or voice frame costs more than skipping (or concealing) it.
"""

import asyncio
import base64
import json
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, NamedTuple, Optional

from aiortc import (RTCConfiguration, RTCIceCandidate, RTCIceServer,
                    RTCPeerConnection, RTCSessionDescription)
from aiortc.sdp import candidate_from_sdp, candidate_to_sdp

from . import protocol as P
from .codec import BUNDLE_MAGIC, PACKET_MAGIC, RBUNDLE_MAGIC
from .media import RateMeter
from .voice_p2p import VOICE_MAGIC

MOTION_MAGICS = (PACKET_MAGIC, BUNDLE_MAGIC, RBUNDLE_MAGIC)

DTLS1_2_VERSION = 0xFEFD          # OpenSSL's constant; pyOpenSSL does not export it


def _pin_dtls_1_2() -> None:
    """Make aiortc negotiate DTLS 1.2 (a no-op where it already does).

    With OpenSSL 3.5+ (cryptography 51 bundles OpenSSL 4.1) DTLS_METHOD offers
    DTLS 1.3 with a hybrid post-quantum key share, and the ClientHello grows
    to ~1.6 KB. aiortc 1.15 pulls each outgoing datagram with
    bio_read(1500), so the hello is cut short, the far side never answers, and
    the call hangs at "connecting" forever. Measured on the RTX 2050 laptop:
    handshake never completes on DTLS 1.3, completes at once on 1.2 (173-byte
    hello, ECDHE-ECDSA-AES128-GCM-SHA256). Browsers' WebRTC stacks use DTLS
    1.2 as well, so nothing is lost."""
    try:
        from aiortc.rtcdtlstransport import RTCCertificate
    except ImportError:                                       # pragma: no cover
        return
    original = RTCCertificate._create_ssl_context
    if getattr(original, "_semface_dtls12", False):
        return

    def create(self, *args, **kwargs):
        ctx = original(self, *args, **kwargs)
        try:
            ctx.set_max_proto_version(DTLS1_2_VERSION)
        except Exception as exc:                              # pragma: no cover
            log.warning("could not pin DTLS 1.2 (%s); the handshake may stall", exc)
        return ctx

    create._semface_dtls12 = True
    RTCCertificate._create_ssl_context = create


_pin_dtls_1_2()


def restrict_host_candidates(allowed: Optional[list[str]]) -> None:
    """Offer only these local addresses as ICE host candidates.

    Each entry is an IP or a prefix ("192.168.8."). "127.0.0.1" is accepted
    too, although aioice never gathers loopback by itself: two clients on one
    machine then talk over loopback only. Useful on laptops with many virtual
    adapters (VPN, Tailscale, Hyper-V, VMware): ICE tries every pair, and a
    pair that passes the small STUN checks can still be the wrong road. None
    or [] keeps aioice's own list."""
    import aioice.ice as ice
    original = getattr(ice, "_semface_get_host_addresses", ice.get_host_addresses)
    ice._semface_get_host_addresses = original
    if not allowed:
        ice.get_host_addresses = original
        return

    def filtered(use_ipv4: bool, use_ipv6: bool) -> list[str]:
        addresses = original(use_ipv4, use_ipv6)
        if use_ipv4 and "127.0.0.1" in allowed:
            addresses.append("127.0.0.1")
        keep = [a for a in addresses if any(a == p or a.startswith(p) for p in allowed)]
        if not keep:
            log.warning("--ice-ip %s matches none of this machine's addresses %s",
                        allowed, addresses)
        return keep

    ice.get_host_addresses = filtered


class TransportCounters(NamedTuple):
    """Datagrams and bytes through the peer connection's DTLS transport since
    it started: everything on the wire (all three channels, SCTP SACKs and
    heartbeats) except the UDP/IP headers and ICE's own STUN checks."""
    packets_sent: int
    bytes_sent: int
    packets_received: int
    bytes_received: int

log = logging.getLogger("peer")

CH_CTRL, CH_BLOB, CH_MOTION = 1, 2, 3
MOTION_BACKPRESSURE_BYTES = 64 * 1024
VOICE_BACKPRESSURE_BYTES = 16 * 1024        # ~0.5 s of voice queued: drop, stay live


DEFAULT_STUN = "stun:stun.l.google.com:19302"


def build_ice_servers(servers) -> list[RTCIceServer]:
    """Normalise an ICE server list.

    `None` means "caller expressed no opinion" and gets the default STUN server;
    an empty list means "no servers at all", which is what loopback and a LAN
    without isolation want. Entries may be plain URL strings or ready-made
    :class:`RTCIceServer` objects — TURN needs the latter, since a URL alone
    cannot carry the credentials TURN authentication requires.
    """
    if servers is None:
        servers = [DEFAULT_STUN]
    out = []
    for server in servers:
        if isinstance(server, RTCIceServer):
            out.append(server)
        elif isinstance(server, dict):
            out.append(RTCIceServer(**server))
        else:
            out.append(RTCIceServer(urls=server))
    return out


@dataclass
class LinkStats:
    motion: RateMeter = field(default_factory=RateMeter)
    audio: RateMeter = field(default_factory=RateMeter)

    def add_motion(self, n: int):
        self.motion.add(n)

    def add_audio(self, n: int):
        self.audio.add(n)

    def kbps(self) -> tuple[float, float]:
        return self.motion.kbps(), self.audio.kbps()

    def fps(self) -> float:
        return self.motion.pps()


# No open channels this long after the peer appeared: give up on the direct
# link and carry the call through the signaling server. ICE on a LAN normally
# connects in well under a second.
RELAY_AFTER_S = 10.0
RELAY_BACKPRESSURE_BYTES = 256 * 1024


class _RelayChannel:
    """Stands in for one RTCDataChannel once a peer is relayed: messages go
    through the signaling websocket (TCP, ordered) instead of SCTP."""

    def __init__(self, peer: "NeuralPeer", ch: int, label: str):
        self._peer, self._ch, self.label = peer, ch, label
        self.readyState = "open"

    @property
    def bufferedAmount(self) -> int:
        return self._peer._relay_buffered

    def send(self, data) -> None:
        self._peer._relay_enqueue(self._ch, data)


class NeuralPeer:
    """Wraps an RTCPeerConnection plus its three channels for a single remote peer."""

    def __init__(self, peer_id: str, name: str, is_offerer: bool,
                 send_signal: Callable[[str, dict], Awaitable[None]],
                 ice_servers: Optional[list[str]] = None,
                 relay_after_s: Optional[float] = RELAY_AFTER_S):
        self.peer_id = peer_id
        self.name = name
        self.is_offerer = is_offerer
        self._send_signal = send_signal
        self.stats_rx = LinkStats()
        self.stats_tx = LinkStats()
        self.connected = asyncio.Event()
        self.closed = False
        # Fallback through the signaling server (use_relay).
        self.relayed = False
        self._relay_q: Optional[asyncio.Queue] = None
        self._relay_task: Optional[asyncio.Task] = None
        self._relay_buffered = 0
        self._watchdog = None
        self.allow_relay = bool(relay_after_s)      # False: direct link only (--transport direct)
        self._relay_after_s = relay_after_s or 0.0
        if self.allow_relay:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                loop = None                         # built outside the event loop (tests)
            if loop is not None:
                self._watchdog = loop.call_later(relay_after_s, self._on_watchdog)

        self.pc = RTCPeerConnection(
            configuration=RTCConfiguration(iceServers=build_ice_servers(ice_servers)))

        self.ctrl = self.pc.createDataChannel(
            "ctrl", negotiated=True, id=CH_CTRL, ordered=True)
        self.blob = self.pc.createDataChannel(
            "blob", negotiated=True, id=CH_BLOB, ordered=True)
        self.motion = self.pc.createDataChannel(
            "motion", negotiated=True, id=CH_MOTION, ordered=False, maxRetransmits=0)

        # Injected by the application.
        self.on_motion: Callable[[str, bytes], None] = lambda pid, data: None
        self.on_voice: Callable[[str, bytes], None] = lambda pid, data: None
        self.on_reference: Callable[[str, list], None] = lambda pid, images: None
        self.on_ctrl: Callable[[str, dict], None] = lambda pid, msg: None
        self.on_state: Callable[[str, str], None] = lambda pid, state: None
        self.on_open: Callable[[str], None] = lambda pid: None

        self._reassembler = P.ReferenceSetAssembler()
        self._channels_open = False
        self._wire_channels()

        @self.pc.on("connectionstatechange")
        async def _on_state():
            if self.relayed:
                return                      # the closed direct link no longer matters
            state = self.pc.connectionState
            log.info("[%s] connection %s", self.name, state)
            if state == "failed" and self.allow_relay and not self.closed:
                await self.use_relay()
                return
            self.on_state(self.peer_id, state)
            if state == "connected":
                self.connected.set()
            elif state in ("failed", "closed"):
                self.connected.clear()

    @property
    def channels(self):
        return (self.ctrl, self.blob, self.motion)

    def _wire_channels(self):
        # The channels are negotiated out-of-band, so they all flip to "open"
        # together once the SCTP association is established — which is strictly
        # after connectionState reports "connected" (that fires on DTLS, one
        # round trip earlier). Anything sent in between is dropped on the floor,
        # so the application waits for this event, not for the state change.
        for channel in self.channels:
            channel.on("open", self._maybe_open)

        self.ctrl.on("message", self._on_ctrl_message)
        self.blob.on("message", self._on_blob_message)
        self.motion.on("message", self._on_motion_message)

    def _on_ctrl_message(self, message):
        if isinstance(message, str):
            try:
                self.on_ctrl(self.peer_id, json.loads(message))
            except json.JSONDecodeError:
                log.warning("[%s] bad ctrl message", self.name)

    def _on_blob_message(self, message):
        if not isinstance(message, bytes):
            return
        try:
            images = self._reassembler.feed(message)
        except ValueError as exc:
            log.debug("[%s] bad reference chunk: %s", self.name, exc)
            return
        if images is not None:
            self.on_reference(self.peer_id, images)

    def _on_motion_message(self, message):
        # Decoding happens in the app's ReceiverCodec; here we only check
        # that it is a SemanticCode packet or bundle and count its bytes.
        if not isinstance(message, bytes):
            return
        if message[:1] == VOICE_MAGIC:
            self.stats_rx.add_audio(len(message))
            self.on_voice(self.peer_id, message)
            return
        if message[:1] not in MOTION_MAGICS:
            return
        self.stats_rx.add_motion(len(message))
        self.on_motion(self.peer_id, message)

    def _maybe_open(self):
        if self._channels_open or any(c.readyState != "open" for c in self.channels):
            return
        self._channels_open = True
        log.info("[%s] datachannels open", self.name)
        self.on_open(self.peer_id)

    # ── negotiation ──────────────────────────────────────────────────────────

    async def start_offer(self):
        offer = await self.pc.createOffer()
        await self.pc.setLocalDescription(offer)
        await self._send_signal(self.peer_id, {
            "kind": "sdp",
            "sdp": self.pc.localDescription.sdp,
            "type": self.pc.localDescription.type,
        })

    async def handle_signal(self, data: dict):
        kind = data.get("kind")
        if kind == "relay":
            await self.use_relay(notify=False)
            return
        if kind == "data":
            if not self.relayed:
                await self.use_relay(notify=False)
            self._relay_receive(data)
            return
        if self.relayed:
            return                          # late SDP/ICE for the abandoned direct link
        if kind == "sdp":
            desc = RTCSessionDescription(sdp=data["sdp"], type=data["type"])
            await self.pc.setRemoteDescription(desc)
            if desc.type == "offer":
                answer = await self.pc.createAnswer()
                await self.pc.setLocalDescription(answer)
                await self._send_signal(self.peer_id, {
                    "kind": "sdp",
                    "sdp": self.pc.localDescription.sdp,
                    "type": self.pc.localDescription.type,
                })
        elif kind == "ice" and data.get("candidate"):
            candidate = candidate_from_sdp(data["candidate"].split(":", 1)[1])
            candidate.sdpMid = data.get("sdpMid")
            candidate.sdpMLineIndex = data.get("sdpMLineIndex")
            await self.pc.addIceCandidate(candidate)

    # ── fallback: the call through the signaling server ─────────────────────

    def _on_watchdog(self):
        self._watchdog = None
        if self.closed or self.relayed or self._channels_open:
            return
        log.warning("[%s] no direct link after %.0f s (connection %s)", self.name,
                    self._relay_after_s, self.pc.connectionState)
        asyncio.ensure_future(self.use_relay())

    async def use_relay(self, notify: bool = True):
        """Carry ctrl, blob and motion through the signaling websocket from now on.

        Called when the direct link fails or does not open in time, when the
        other side says it has switched, or at once with --transport relay.
        The direct connection is closed; both sides end up relayed, since the
        first relayed message (or the "relay" notice) switches the other one."""
        if self.relayed or self.closed:
            return
        self.relayed = True
        if self._watchdog is not None:
            self._watchdog.cancel()
            self._watchdog = None
        self._relay_q = asyncio.Queue()
        self._relay_task = asyncio.ensure_future(self._relay_pump())
        if notify:
            self._relay_q.put_nowait((0, {"kind": "relay"}))
        log.warning("[%s] direct link unavailable: relaying the call through the signaling server",
                    self.name)
        self.ctrl = _RelayChannel(self, CH_CTRL, "ctrl")
        self.blob = _RelayChannel(self, CH_BLOB, "blob")
        self.motion = _RelayChannel(self, CH_MOTION, "motion")
        asyncio.ensure_future(self._close_direct())
        self.connected.set()
        self.on_state(self.peer_id, "connected")
        if self._channels_open:             # the direct link had worked: channels stay "open"
            return
        self._maybe_open()

    async def _close_direct(self):
        try:
            await self.pc.close()
        except Exception:
            pass

    def _relay_enqueue(self, ch: int, data) -> None:
        if self._relay_q is None:
            return
        if isinstance(data, str):
            msg, size = {"kind": "data", "ch": ch, "t": data}, len(data)
        else:
            msg, size = {"kind": "data", "ch": ch, "b": base64.b64encode(bytes(data)).decode("ascii")}, len(data)
        self._relay_buffered += size
        self._relay_q.put_nowait((size, msg))

    async def _relay_pump(self):
        """One sender per peer keeps the relayed messages in order."""
        q = self._relay_q
        while True:
            item = await q.get()
            if item is None:
                return
            size, msg = item
            try:
                await self._send_signal(self.peer_id, msg)
            except Exception as exc:
                log.debug("[%s] relay send failed: %s", self.name, exc)
            finally:
                self._relay_buffered -= size

    def _relay_receive(self, data: dict) -> None:
        ch = data.get("ch")
        try:
            payload = data["t"] if "t" in data else base64.b64decode(data.get("b", ""))
        except (ValueError, TypeError):
            return
        if ch == CH_CTRL:
            self._on_ctrl_message(payload)
        elif ch == CH_BLOB:
            self._on_blob_message(payload)
        elif ch == CH_MOTION:
            self._on_motion_message(payload)

    # ── sending ──────────────────────────────────────────────────────────────

    def send_ctrl(self, message: dict) -> bool:
        if self.ctrl.readyState != "open":
            return False
        self.ctrl.send(json.dumps(message))
        return True

    def send_reference(self, set_id: int, jpegs: list) -> bool:
        """Send the whole reference set (reliable, ordered channel)."""
        if self.blob.readyState != "open":
            return False
        for chunk in P.pack_reference_set(set_id, jpegs):
            self.blob.send(chunk)
        return True

    def send_motion(self, payload: bytes) -> bool:
        if self.motion.readyState != "open":
            return False
        limit = RELAY_BACKPRESSURE_BYTES if self.relayed else MOTION_BACKPRESSURE_BYTES
        if self.motion.bufferedAmount > limit:
            return False                     # congested: skip rather than queue
        self.motion.send(payload)
        self.stats_tx.add_motion(len(payload))
        return True

    def send_voice(self, payload: bytes) -> bool:
        """One 'O' voice message on the motion channel (voice_p2p.py)."""
        if self.motion.readyState != "open":
            return False
        limit = RELAY_BACKPRESSURE_BYTES if self.relayed else VOICE_BACKPRESSURE_BYTES
        if self.motion.bufferedAmount > limit:
            return False                     # congested: skip rather than queue
        self.motion.send(payload)
        self.stats_tx.add_audio(len(payload))
        return True

    def transport_counters(self) -> Optional[TransportCounters]:
        """Measured DTLS-level traffic, or None if aiortc does not expose it.

        aiortc's RTCPeerConnection.getStats() only reports RTP senders and
        receivers, and this app has none, so the counters are read from the
        DTLS transport under the SCTP association (a private method; checked
        against aiortc 1.15)."""
        if self.relayed:
            return None
        try:
            dtls = self.pc.sctp.transport
            for stats in dtls._get_stats().values():
                if getattr(stats, "type", "") == "transport":
                    return TransportCounters(stats.packetsSent, stats.bytesSent,
                                             stats.packetsReceived, stats.bytesReceived)
        except Exception as exc:
            log.debug("[%s] no transport stats: %s", self.name, exc)
        return None

    async def close(self):
        if self.closed:
            return
        self.closed = True
        if self._watchdog is not None:
            self._watchdog.cancel()
            self._watchdog = None
        if self._relay_q is not None:
            self._relay_q.put_nowait(None)
        try:
            await self.pc.close()
        except Exception:
            pass
