"""Provenance signals: write the AI tags a well-behaved generator would add, and read them back.

Three kinds of embedded signal are covered:

* ``iptc``  - an XMP packet carrying the IPTC DigitalSourceType
  ``trainedAlgorithmicMedia`` (the IPTC Photo Metadata Standard field Pinterest
  says it reads).
* ``c2pa``  - a signed C2PA manifest whose ``c2pa.created`` action carries the
  same DigitalSourceType (Content Credentials). Optional: needs ``c2pa-python``.
* ``gentext`` - the plain-text generation parameters that popular Stable
  Diffusion front-ends write into PNG text chunks (``parameters``).

Everything here works on raw bytes so it behaves like an upload pipeline that
only ever sees the file a user posts.
"""

from __future__ import annotations

import datetime
import io
import json
from dataclasses import dataclass, field
from functools import lru_cache

from PIL import Image, PngImagePlugin

AI_SOURCE_TYPE = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
COMPOSITE_SOURCE_TYPE = (
    "http://cv.iptc.org/newscodes/digitalsourcetype/compositeWithTrainedAlgorithmicMedia"
)
_AI_TYPES = (AI_SOURCE_TYPE, COMPOSITE_SOURCE_TYPE)

SIGNALS = ("iptc", "c2pa", "gentext")

XMP_PACKET = (
    '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    '<x:xmpmeta xmlns:x="adobe:ns:meta/">'
    '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about="" '
    'xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" '
    'xmlns:xmp="http://ns.adobe.com/xap/1.0/">'
    f"<Iptc4xmpExt:DigitalSourceType>{AI_SOURCE_TYPE}</Iptc4xmpExt:DigitalSourceType>"
    "<xmp:CreatorTool>LabelDrift synthetic generator</xmp:CreatorTool>"
    "</rdf:Description></rdf:RDF></x:xmpmeta>"
    '<?xpacket end="w"?>'
)

GEN_PARAMETERS = (
    "a cozy reading nook with plants, golden hour, 35mm photo\n"
    "Negative prompt: blurry\n"
    "Steps: 30, Sampler: DPM++ 2M, CFG scale: 7, Seed: 1234, Model: sdxl_base_1.0"
)


# --------------------------------------------------------------------------- C2PA


def c2pa_available() -> bool:
    try:
        import c2pa  # noqa: F401
    except Exception:
        return False
    return True


@lru_cache(maxsize=1)
def _test_signer_material() -> tuple[bytes, bytes]:
    """Build a throwaway CA + leaf certificate for signing test manifests.

    The certificates are generated fresh per process and are not trusted by
    anyone; that is fine because the study measures whether a manifest
    *survives*, not whether its signer is trusted.
    """
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    def name(cn: str) -> x509.Name:
        return x509.Name(
            [
                x509.NameAttribute(NameOID.COMMON_NAME, cn),
                x509.NameAttribute(NameOID.ORGANIZATION_NAME, "LabelDrift Test"),
            ]
        )

    def usage(cert_sign: bool) -> x509.KeyUsage:
        return x509.KeyUsage(
            digital_signature=True,
            content_commitment=False,
            key_encipherment=False,
            data_encipherment=False,
            key_agreement=False,
            key_cert_sign=cert_sign,
            crl_sign=cert_sign,
            encipher_only=False,
            decipher_only=False,
        )

    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca = (
        x509.CertificateBuilder()
        .subject_name(name("LabelDrift Test CA"))
        .issuer_name(name("LabelDrift Test CA"))
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
        .add_extension(usage(True), True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), False)
        .sign(ca_key, hashes.SHA256())
    )
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf = (
        x509.CertificateBuilder()
        .subject_name(name("LabelDrift Test Generator"))
        .issuer_name(ca.subject)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
        .add_extension(usage(False), True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key()), False)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), False
        )
        .sign(ca_key, hashes.SHA256())
    )
    chain = leaf.public_bytes(serialization.Encoding.PEM) + ca.public_bytes(
        serialization.Encoding.PEM
    )
    key = leaf_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return chain, key


def _c2pa_sign(data: bytes, mime: str, title: str) -> bytes:
    import c2pa

    chain, key = _test_signer_material()
    info = c2pa.C2paSignerInfo(alg=b"es256", sign_cert=chain, private_key=key, ta_url=None)
    signer = c2pa.Signer.from_info(info)
    manifest = {
        "claim_generator_info": [{"name": "LabelDrift synthetic generator", "version": "0.1"}],
        "title": title,
        "assertions": [
            {
                "label": "c2pa.actions",
                "data": {
                    "actions": [{"action": "c2pa.created", "digitalSourceType": AI_SOURCE_TYPE}]
                },
            }
        ],
    }
    src, dst = io.BytesIO(data), io.BytesIO()
    with c2pa.Builder(manifest) as builder:
        builder.sign(signer, mime, src, dst)
    return dst.getvalue()


# --------------------------------------------------------------------------- writing


def tag_as_ai(img: Image.Image, fmt: str = "PNG", c2pa: bool | None = None) -> bytes:
    """Encode ``img`` the way a well-behaved AI generator would: with every tag on.

    ``fmt`` is ``PNG`` or ``JPEG``. C2PA is added when ``c2pa-python`` is
    installed unless ``c2pa=False``.
    """
    fmt = fmt.upper()
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    if fmt == "PNG":
        info = PngImagePlugin.PngInfo()
        info.add_itxt("XML:com.adobe.xmp", XMP_PACKET)
        info.add_text("parameters", GEN_PARAMETERS)
        rgb.save(buf, "PNG", pnginfo=info)
        mime = "image/png"
    elif fmt == "JPEG":
        rgb.save(buf, "JPEG", quality=95, xmp=XMP_PACKET.encode("utf-8"))
        mime = "image/jpeg"
    else:
        raise ValueError(f"unsupported generator format {fmt}")
    data = buf.getvalue()
    if c2pa is None:
        c2pa = c2pa_available()
    if c2pa:
        data = _c2pa_sign(data, mime, f"generated.{fmt.lower()}")
    return data


# --------------------------------------------------------------------------- reading


@dataclass
class Provenance:
    iptc: bool = False
    c2pa: bool = False
    c2pa_valid: bool = False
    gentext: bool = False
    notes: list[str] = field(default_factory=list)

    @property
    def any(self) -> bool:
        return self.iptc or self.c2pa or self.gentext

    def as_dict(self) -> dict:
        return {
            "iptc": self.iptc,
            "c2pa": self.c2pa,
            "c2pa_valid": self.c2pa_valid,
            "gentext": self.gentext,
            "any": self.any,
        }


def _decode_raw_profile(val: str) -> str:
    """ImageMagick stores XMP in PNGs as 'Raw profile type xmp': a header then hex."""
    lines = val.strip().splitlines()
    try:
        return bytes.fromhex("".join(lines[2:])).decode("utf-8", "ignore")
    except ValueError:
        return ""


def _xmp_text(img: Image.Image) -> str:
    """Every place an XMP packet (or a flattened copy of its fields) can live."""
    parts = []
    for key, val in img.info.items():
        if isinstance(val, bytes):
            val = val.decode("utf-8", "ignore")
        if not isinstance(val, str):
            continue
        if key == "Raw profile type xmp":
            parts.append(_decode_raw_profile(val))
        elif key in ("xmp", "XML:com.adobe.xmp") or key.startswith("Iptc4xmpExt:"):
            parts.append(val)
    return "\n".join(parts)


_MIME = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


def _read_c2pa(data: bytes, fmt: str) -> tuple[bool, bool]:
    """Return (manifest_says_ai, manifest_valid)."""
    if b"c2pa" not in data:
        return False, False
    if not c2pa_available() or fmt not in _MIME:
        # Can't parse: a manifest store is probably present, validity unknown.
        return b"jumb" in data, False
    import c2pa

    try:
        with c2pa.Reader(_MIME[fmt], io.BytesIO(data)) as reader:
            report = json.loads(reader.json())
    except Exception:
        return False, False
    says_ai = any(t in json.dumps(report.get("manifests", {})) for t in _AI_TYPES)
    statuses = report.get("validation_status") or []
    # Untrusted signer is expected for our test certificates; anything else
    # (hash mismatch, malformed claim, ...) means the binding is broken.
    hard_fail = [
        s
        for s in statuses
        if "untrusted" not in s.get("code", "") and "trust" not in s.get("code", "")
    ]
    return says_ai, says_ai and not hard_fail


def read_provenance(data: bytes) -> Provenance:
    """Look for every AI signal in an encoded image file."""
    prov = Provenance()
    try:
        img = Image.open(io.BytesIO(data))
        fmt = img.format or ""
        img.load()  # PNG text chunks after the image data only appear after load()
    except Exception as exc:  # pragma: no cover - corrupt input
        prov.notes.append(f"unreadable: {exc}")
        return prov
    xmp = _xmp_text(img)
    prov.iptc = any(t in xmp for t in _AI_TYPES)
    prov.gentext = any(k in img.info for k in ("parameters", "prompt", "workflow"))
    prov.c2pa, prov.c2pa_valid = _read_c2pa(data, fmt)
    return prov
