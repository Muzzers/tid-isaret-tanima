"""Hizli egitim: features.augment'in (ayna + saglam) ekran kartinda toplu calisan karsiligi.

--sozluk yok   : yalnizca AUTSL
--sozluk yari  : sozlugun kelimelerinin yarisi egitime, diger yarisi olcume (secim asamasi)
--sozluk tam   : hepsi egitime (son model)
--diger        : AUTSL disindaki sozluk kelimeleri ek sinif olarak (egitim sonunda atilir)
--val_dahil    : AUTSL dogrulama kumesi de egitime girer (yalnizca ayarlar secildikten sonra)
Test kumesi burada HIC olculmez; test.py yalnizca son modeller icin calisir.
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
K = Path(__file__).resolve().parents[2]; dev = "cuda"
AYNA_IDX = torch.tensor(list(range(42, 84)) + list(range(0, 42)) + [84 + 2 * p + c for p in (0, 2, 1, 4, 3, 6, 5) for c in (0, 1)] + [99, 98], device=dev)
AYNA_ISR = torch.tensor([-1., 1.] * 49 + [1., 1.], device=dev)


class Havuz:
    """Degisken uzunluklu butun videolar ekran karti belleginde; istenen batch'i artirarak verir."""

    def __init__(s, parcalar):
        s.x = torch.cat([torch.tensor(p["x"]) for p in parcalar]).to(dev)
        s.t = torch.tensor(np.concatenate([p["boy"] for p in parcalar]), device=dev)
        s.bas = torch.cumsum(s.t, 0) - s.t
        s.y = torch.tensor(np.concatenate([p["y"] for p in parcalar]), device=dev)

    def ver(s, i, T=64):
        B = len(i); t = s.t[i]; r = lambda *k: torch.rand(B, *k, device=dev)
        bos = (r() < .5).float()  # basta/sonda eller asagida bekleme
        n0 = (t * r() * .4 * (r() < .5) * bos).long(); n1 = (t * r() * .4 * (r() < .5) * bos).long()
        top = n0 + t + n1
        adim = torch.tensor([1, 1, 2, 3], device=dev)[torch.randint(4, (B,), device=dev)]
        o = (r() * adim).long(); L = (top - o + adim - 1) // adim
        kisa = L < 8; adim = torch.where(kisa, 1, adim); o = torch.where(kisa, 0, o); L = torch.where(kisa, top, L)
        cut = L // 10; a = (r() * (cut + 1)).long(); b = L - (r() * (cut + 1)).long()
        u = a[:, None] + torch.linspace(0, 1, T, device=dev)[None] * (b - a - 1)[:, None]
        lo = u.floor().long(); hi = torch.minimum(lo + 1, (b - 1)[:, None]); w = (u - lo)[..., None]
        # kare basina bozulmalar, ayni kare iki kez okunursa ayni gurultu gelsin diye once uretilir
        M = int(top.max()); el_p = (r() < .5).float() * r() * .3
        kayip = (torch.rand(B, M, 2, device=dev) > el_p[:, None, None]).float()
        sd = (r() < .5).float() * r() * .04
        gur = torch.randn(B, M, 98, device=dev) * sd[:, None, None]
        bek = torch.randn(B, M, 14, device=dev) * .01

        def kare(j):
            f = o[:, None] + adim[:, None] * j; g = f - n0[:, None]
            ic = ((g >= 0) & (g < t[:, None])).float()[..., None]
            v = s.x[s.bas[i][:, None] + g.clamp(min=0).minimum(t[:, None] - 1)].float()
            al = lambda z: z.gather(1, f[..., None].expand(-1, -1, z.shape[2]))
            ok = v[..., 98:] * ic * al(kayip)
            n = al(gur)
            h = (v[..., :84] + n[..., :84]) * ok.repeat_interleave(42, -1)
            return torch.cat([h, v[..., 84:98] + n[..., 84:] + al(bek) * (1 - ic), ok], -1)

        v = kare(lo) * (1 - w) + kare(hi) * w
        ok = (v[..., 98:] > .5).float()
        ay = (r() < .5)[:, None, None]
        v = torch.where(ay, v[..., AYNA_IDX] * AYNA_ISR, v); ok = torch.where(ay, ok.flip(-1), ok)
        aci = (r() * 20 - 10) * math.pi / 180; c, sn = aci.cos()[:, None, None], aci.sin()[:, None, None]
        q = v[..., :98].unflatten(-1, (49, 2)); X, Y = q[..., 0], q[..., 1]
        ol = .9 + .2 * r(); kay = torch.randn(B, 2, device=dev) * .05
        X, Y = (X * c - Y * sn) * ol[:, None, None] + kay[:, :1, None], (X * sn + Y * c) * (ol * (.7 + .6 * r()))[:, None, None] + kay[:, 1:, None]
        q = torch.stack([X, Y], -1).flatten(-2)
        return torch.cat([q[..., :84] * ok.repeat_interleave(42, -1), q[..., 84:], ok], -1), s.y[i]


class Ozellik(nn.Module):
    """Girdiden modelin icinde turetilen ek ozellikler: bilege gore el sekli ve kareden kareye hareket."""

    def forward(s, x):
        ok = x[..., 98:]
        h = x[..., :84].unflatten(-1, (42, 2))
        bilek = torch.cat([h[..., :1, :].expand(-1, -1, 21, -1), h[..., 21:22, :].expand(-1, -1, 21, -1)], -2)
        hiz = F.pad(x[:, 1:, :98] - x[:, :-1, :98], (0, 0, 1, 0))
        return torch.cat([x, (h - bilek).flatten(-2) * 3, hiz * 3], -1)


class Model(nn.Module):
    def __init__(s, n_cls, d=256, katman=2, bas=4, drop=.1, ek=False):
        super().__init__()
        s.oz = Ozellik() if ek else nn.Identity()
        g = 282 if ek else 100; c = d // 2
        s.conv = nn.Sequential(nn.Conv1d(g, c, 5, padding=2), nn.BatchNorm1d(c), nn.GELU(), nn.Dropout(drop),
                               nn.Conv1d(c, d, 3, padding=1, stride=2), nn.BatchNorm1d(d), nn.GELU(),
                               nn.Conv1d(d, d, 3, padding=1), nn.BatchNorm1d(d), nn.GELU())
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.) / d)); p = torch.arange(32.)[:, None] * div
        s.register_buffer("pe", torch.stack([p.sin(), p.cos()], -1).flatten(1)[None], persistent=False)
        s.transformer = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, bas, d * 2, drop, "gelu", batch_first=True, norm_first=True), katman, enable_nested_tensor=False)
        s.norm = nn.LayerNorm(d); s.son = nn.Dropout(drop); s.out = nn.Linear(d, n_cls)

    def forward(s, x):
        h = s.conv(s.oz(x).transpose(1, 2)).transpose(1, 2)
        return s.out(s.son(s.norm(s.transformer(h + s.pe).mean(1))))


def tahmin(m, x):
    m.eval()
    with torch.no_grad():
        return torch.cat([m(torch.tensor(x[i:i + 1024], device=dev, dtype=torch.float32))[:, :226].softmax(1) for i in range(0, len(x), 1024)]).cpu().numpy()


def tahmin_tam(m, x):
    """'isaret degil' payi dusulmeden 226 olasilik (toplami 1'den az olabilir)"""
    m.eval()
    with torch.no_grad():
        return torch.cat([m(torch.tensor(x[i:i + 1024], device=dev, dtype=torch.float32)).softmax(1)[:, :226] for i in range(0, len(x), 1024)]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ad", required=True); ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--wd", type=float, default=.01); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--d", type=int, default=256); ap.add_argument("--katman", type=int, default=2); ap.add_argument("--drop", type=float, default=.1)
    ap.add_argument("--ek", action="store_true"); ap.add_argument("--mixup", type=float, default=0.)
    ap.add_argument("--sozluk", choices=["yok", "yari", "tam"], default="yok"); ap.add_argument("--sozluk_kat", type=int, default=8)
    ap.add_argument("--diger", type=int, default=0, help="AUTSL disi sozluk videolarinin epoch basina tekrari"); ap.add_argument("--red", type=int, default=0, help="1: isaret degil sinifi (226) + akis parcalari"); ap.add_argument("--akis_n", type=int, default=24000); ap.add_argument("--oov", choices=["yari", "tam"], default="yari")
    ap.add_argument("--val_dahil", action="store_true")
    ap.add_argument("--ogretmen", default="", help="virgullu checkpoint adlari: damitma"); ap.add_argument("--max_adim", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True
    yukle = lambda n: dict(np.load(K / "data/onbellek" / f"{n}.npz"))
    tr, va, sz = yukle("train"), yukle("val"), yukle("sozluk")
    parca = [tr] + ([va] if a.val_dahil else []) + [sz]
    if a.red:
        on = ["akis", "akis2"][:a.red]; ak = [yukle(o + "_train") for o in on] + ([yukle(o + "_val") for o in on] if a.val_dahil else []); parca += ak
    h = Havuz(parca); n_a = len(tr["y"]) + (len(va["y"]) if a.val_dahil else 0)
    ys = sz["y"]; yariA = np.isin(ys, np.arange(0, 226, 2)); sec = np.zeros(len(ys), bool)
    if a.sozluk != "yok": sec = (ys < 226) & (yariA if a.sozluk == "yari" else True)
    liste = np.concatenate([np.arange(n_a), np.repeat(n_a + np.where(sec)[0], a.sozluk_kat), np.repeat(n_a + np.where(ys >= 226)[0], a.diger)])
    n_cls = int(ys.max()) + 1 if a.diger else 226 + (a.red > 0)
    if a.red:  # AUTSL disi sozluk kelimeleri de "isaret degil"; tek numarali kelimeler olcum icin ayrilir
        ilk_ak = n_a + len(ys); n_ak = len(h.y) - ilk_ak; h.y = torch.where(h.y >= 226, 226, h.y)
        oov = (ys >= 226) & ((ys % 2 == 0) | (a.oov == "tam")); liste = np.concatenate([liste, n_a + np.where(oov)[0]])
    m = Model(n_cls, a.d, a.katman, 4, a.drop, a.ek).to(dev); ema = Model(n_cls, a.d, a.katman, 4, a.drop, a.ek).to(dev); ema.load_state_dict(m.state_dict())
    ogr = [yukle_model(o) for o in a.ogretmen.split(",") if o]
    agr = [p for p in m.parameters() if p.ndim > 1]; dig = [p for p in m.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=agr, weight_decay=a.wd), dict(params=dig, weight_decay=0)], lr=a.lr, fused=True)
    top = a.epochs * (len(liste) // a.batch); isin = min(1000, top // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / isin) * .5 * (1 + math.cos(math.pi * i / top)))
    print(f"{a.ad}: {len(liste)} ornek/epoch, {n_cls} sinif, {sum(p.numel() for p in m.parameters()) / 1e6:.2f} M parametre", flush=True)
    dis = (ys < 226) & ~yariA; t0 = time.time(); adim = 0; gec = []
    rng = np.random.default_rng(a.seed)

    def olc():
        r = dict(val=float((tahmin(ema, va["sabit"]).argmax(1) == va["y"]).mean()), ayna=float((tahmin(ema, va["ayna"]).argmax(1) == va["y"]).mean()),
                 karma=float((tahmin(ema, va["karma"]).argmax(1) == va["y"]).mean()))
        s = tahmin(ema, sz["sabit"][dis]).argsort(1)[:, ::-1]; yy = ys[dis][:, None]
        r["sozluk1"], r["sozluk5"] = float((s[:, :1] == yy).any(1).mean()), float((s[:, :5] == yy).any(1).mean())
        return {k: round(100 * v, 2) for k, v in r.items()}

    for ep in range(1, a.epochs + 1):
        m.train(); sira = torch.tensor(rng.permutation(np.concatenate([liste, ilk_ak + rng.choice(n_ak, min(a.akis_n, n_ak), replace=False)]) if a.red else liste), device=dev); kayip = 0.
        for b in range(0, len(sira) - a.batch + 1, a.batch):
            x, y = h.ver(sira[b:b + a.batch])
            hedef = F.one_hot(y, n_cls).float() * .9 + .1 / n_cls
            if a.mixup:
                l = float(rng.beta(a.mixup, a.mixup)); p = torch.randperm(len(x), device=dev); x = l * x + (1 - l) * x[p]; hedef = l * hedef + (1 - l) * hedef[p]
            with torch.autocast(dev, dtype=torch.bfloat16):
                z = m(x)
            z = z.float(); L = -(hedef * z.log_softmax(1)).sum(1).mean()
            if ogr:
                with torch.no_grad(): q = sum((o(x)[:, :226] / 2).softmax(1) for o in ogr) / len(ogr)
                L = .3 * L - .7 * 4 * (q * (z[:, :226] / 2).log_softmax(1)).sum(1).mean()
            opt.zero_grad(); L.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step(); adim += 1
            kayip += L.detach(); e = min(.999, (1 + adim) / (10 + adim))
            with torch.no_grad():
                for p, q in zip(ema.state_dict().values(), m.state_dict().values()):
                    p.lerp_(q, 1 - e) if p.is_floating_point() else p.copy_(q)
            if a.max_adim and adim >= a.max_adim: print("sn/adim", (time.time() - t0) / adim); return
        if ep % 10 == 0 or ep == a.epochs or ep == 1:
            r = olc(); gec.append(dict(ep=ep, **r)); print(f"ep {ep:3d} kayip {float(kayip) / (len(sira) // a.batch):.3f} {r} {time.time() - t0:.0f}sn", flush=True)
    st = {k: v.cpu() for k, v in ema.state_dict().items()}  # son EMA agirligi: val'e gore epoch secilmez
    if not a.red: st["out.weight"], st["out.bias"] = st["out.weight"][:226].clone(), st["out.bias"][:226].clone()
    torch.save(dict(state=st, ayar=vars(a), sonuc=gec[-1]), K / "checkpoints" / f"{a.ad}.pt")
    (K / "loglar" / f"{a.ad}.json").write_text(json.dumps(dict(ayar=vars(a), gecmis=gec, sure=round(time.time() - t0)), indent=1))
    print("BITTI", a.ad, gec[-1], flush=True)


def yukle_model(ad):
    c = torch.load(K / "checkpoints" / f"{ad}.pt", map_location=dev); a = c["ayar"]
    m = Model(len(c["state"]["out.bias"]), a["d"], a["katman"], 4, a["drop"], a["ek"]).to(dev); m.load_state_dict(c["state"]); return m.eval()


if __name__ == "__main__":
    main()
