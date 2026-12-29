"""Uygulamadaki modelin eğitimi. Veri artırma (features.augment karşılığı) ekran kartında toplu yapılır.

--sozluk yok | yari | tam   TİD Sözlüğü: hiç / kelimelerin yarısı (ayar seçerken) / hepsi (son model)
--diger N                   AUTSL dışı sözlük kelimeleri ek sınıf olarak, epoch başına N kez
--red 1 | 2                 "tek bir işaret değil" sınıfı ve akış parçaları (parca_veri.py, cozucu_veri.py)
--canli                     canlı kullanım: beklerken görünen eller (masa, kucak), kadrajdan çıkan el
--val_dahil                 doğrulama kümesi de eğitime girer; yalnızca ayarlar seçildikten sonra

Test kümesi burada hiç ölçülmez, onun için son_test.py kullanılır.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KOK = Path(__file__).resolve().parents[2]
RED = 226
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Ayna görüntüsü: iki el ve gövdenin sol-sağ noktaları yer değiştirir, x'in işareti döner.
AYNA_SIRA = [*range(42, 84), *range(42), *[84 + 2 * p + c for p in (0, 2, 1, 4, 3, 6, 5) for c in (0, 1)], 99, 98]
AYNA_SIRA = torch.tensor(AYNA_SIRA, device=dev)
AYNA_ISARET = torch.tensor([-1.0, 1.0] * 49 + [1.0, 1.0], device=dev)


def yukle(ad):
    return dict(np.load(KOK / "data/onbellek" / f"{ad}.npz"))


def bos_sozluk():
    """data/onbellek/sozluk.npz yoksa: eğitim yalnızca AUTSL ile yapılır."""
    return {
        "x": np.zeros((0, 100), np.float16),
        "boy": np.zeros(0, np.int64),
        "y": np.zeros(0, np.int64),
        "sabit": np.zeros((0, 64, 100), np.float32),
    }


class Havuz:
    """Bütün videolar ekran kartı belleğinde durur; istenenler artırılmış ve 64 kareye örneklenmiş olarak alınır."""

    def __init__(self, kumeler, canli=False):
        self.canli = canli
        self.x = torch.cat([torch.tensor(k["x"]) for k in kumeler]).to(dev)
        self.boy = torch.tensor(np.concatenate([k["boy"] for k in kumeler]), device=dev)
        self.bas = torch.cumsum(self.boy, 0) - self.boy
        self.y = torch.tensor(np.concatenate([k["y"] for k in kumeler]), device=dev)

    def ver(self, sira, uzunluk=64):
        n = len(sira)
        boy = self.boy[sira]

        def rastgele():
            return torch.rand(n, device=dev)

        def bazen():
            return (rastgele() < 0.5).float()

        # Kayıt erken başlamış ya da geç bitmiş gibi, başa ve sona eller aşağıda kareler
        bekleme = bazen()
        once = (boy * rastgele() * 0.4 * bazen() * bekleme).long()
        sonra = (boy * rastgele() * 0.4 * bazen() * bekleme).long()
        toplam = once + boy + sonra

        # Telefonun düşük kare hızı: her 1, 2 ya da 3 kareden biri alınır; 8 kareden az kalacaksa seyreltilmez
        adim = torch.tensor([1, 1, 2, 3], device=dev)[torch.randint(4, (n,), device=dev)]
        ilk = (rastgele() * adim).long()
        kalan = (toplam - ilk + adim - 1) // adim
        kisa = kalan < 8
        adim, ilk = torch.where(kisa, 1, adim), torch.where(kisa, 0, ilk)
        kalan = torch.where(kisa, toplam, kalan)

        # İki uçtan %10'a kadar kırpma, sonra sabit uzunluğa örnekleme
        pay = kalan // 10
        a = (rastgele() * (pay + 1)).long()
        b = kalan - (rastgele() * (pay + 1)).long()
        konum = a[:, None] + torch.linspace(0, 1, uzunluk, device=dev)[None] * (b - a - 1)[:, None]
        alt = konum.floor().long()
        ust = torch.minimum(alt + 1, (b - 1)[:, None])
        agirlik = (konum - alt)[..., None]

        # Bozulmalar kare başına önceden üretilir: aynı kare iki kez okunursa aynı gürültü gelmeli
        en_uzun = int(toplam.max())
        kayip_orani = bazen() * rastgele() * 0.3
        gorunen = (torch.rand(n, en_uzun, 2, device=dev) > kayip_orani[:, None, None]).float()
        titreme_boyu = bazen() * rastgele() * 0.04
        titreme = torch.randn(n, en_uzun, 98, device=dev) * titreme_boyu[:, None, None]
        oynama = torch.randn(n, en_uzun, 14, device=dev) * 0.01

        if self.canli:
            # Kayıtların yarısında bekleyen eller görünür: omuzlardan 0,75-1,4 omuz genişliği aşağıda (masa, kucak, yan)
            bekleyen_gorunur = (rastgele() < 0.5)[:, None, None]
            yan = 0.2 + 0.3 * torch.rand(n, 2, device=dev)
            asagi = (0.75 + 0.65 * rastgele())[:, None] + 0.05 * torch.randn(n, 2, device=dev)
            yer = torch.stack([yan * torch.tensor([1.0, -1.0], device=dev), asagi], -1)  # [n, el, xy]
            # Beşte birinde kadraj dar: bileği sınırın dışında kalan el görünmez
            dar = rastgele() < 0.2
            alt_sinir = torch.where(dar, 1.1 + 0.8 * rastgele(), 99.0)[:, None, None]
            yan_sinir = torch.where(dar, 1.0 + 0.6 * rastgele(), 99.0)[:, None, None]

        def kare(j):
            f = ilk[:, None] + adim[:, None] * j
            videoda = f - once[:, None]
            isaret_var = ((videoda >= 0) & (videoda < boy[:, None])).float()[..., None]
            v = self.x[self.bas[sira][:, None] + videoda.clamp(min=0).minimum(boy[:, None] - 1)].float()

            def sec(z):
                return z.gather(1, f[..., None].expand(-1, -1, z.shape[2]))

            isaret_ya_da_bekleme = isaret_var
            if self.canli:
                bekliyor = (isaret_var < 0.5) & bekleyen_gorunur
                eller = v[..., :84].unflatten(-1, (2, 21, 2))
                duran = (eller - eller[..., :1, :] + yer[:, None, :, None, :]).flatten(-3)
                bilekler = yer.flatten(1)[:, None].expand(-1, v.shape[1], -1)
                duran = torch.cat([duran, v[..., 84:94], bilekler, v[..., 98:]], -1)
                v = torch.where(bekliyor, duran, v)
                isaret_ya_da_bekleme = torch.where(bekliyor, 1.0, isaret_var)
                bilek_x, bilek_y = v[..., [0, 42]], v[..., [1, 43]]
                kadrajda = (bilek_y < alt_sinir) & (bilek_x.abs() < yan_sinir)
                isaret_ya_da_bekleme = isaret_ya_da_bekleme * kadrajda
            el_var = v[..., 98:] * isaret_ya_da_bekleme * sec(gorunen)
            t = sec(titreme)
            eller = (v[..., :84] + t[..., :84]) * el_var.repeat_interleave(42, -1)
            govde = v[..., 84:98] + t[..., 84:] + sec(oynama) * (1 - isaret_var)
            return torch.cat([eller, govde, el_var], -1)

        v = kare(alt) * (1 - agirlik) + kare(ust) * agirlik
        el_var = (v[..., 98:] > 0.5).float()

        ayna = (rastgele() < 0.5)[:, None, None]
        v = torch.where(ayna, v[..., AYNA_SIRA] * AYNA_ISARET, v)
        el_var = torch.where(ayna, el_var.flip(-1), el_var)

        # ±10 derece dönme, ölçek, kaydırma; dikey ölçek kameranın aşağıdan ya da yukarıdan bakmasını taklit eder
        aci = (rastgele() * 20 - 10) * math.pi / 180
        cos, sin = aci.cos()[:, None, None], aci.sin()[:, None, None]
        noktalar = v[..., :98].unflatten(-1, (49, 2))
        x, y = noktalar[..., 0], noktalar[..., 1]
        olcek = 0.9 + 0.2 * rastgele()
        kayma = torch.randn(n, 2, device=dev) * 0.05
        dikey = olcek * (0.7 + 0.6 * rastgele())
        yeni_x = (x * cos - y * sin) * olcek[:, None, None] + kayma[:, :1, None]
        yeni_y = (x * sin + y * cos) * dikey[:, None, None] + kayma[:, 1:, None]
        noktalar = torch.stack([yeni_x, yeni_y], -1).flatten(-2)
        eller = noktalar[..., :84] * el_var.repeat_interleave(42, -1)
        return torch.cat([eller, noktalar[..., 84:], el_var], -1), self.y[sira]


class Ozellik(nn.Module):
    """Koordinatlara iki bilgi ekler: elin bileğe göre şekli ve kareden kareye hareket."""

    def forward(self, x):
        eller = x[..., :84].unflatten(-1, (42, 2))
        bilek1, bilek2 = eller[..., :1, :], eller[..., 21:22, :]
        bilek = torch.cat([bilek1.expand(-1, -1, 21, -1), bilek2.expand(-1, -1, 21, -1)], -2)
        hareket = F.pad(x[:, 1:, :98] - x[:, :-1, :98], (0, 0, 1, 0))
        return torch.cat([x, (eller - bilek).flatten(-2) * 3, hareket * 3], -1)


class Model(nn.Module):
    """1B-CNN + Transformer. Katman adları kayıtlı ağırlıklarda geçtiği için değiştirilmemeli."""

    def __init__(self, sinif, d=256, katman=2, bas=4, drop=0.1, ek=False):
        super().__init__()
        self.oz = Ozellik() if ek else nn.Identity()
        self.conv = nn.Sequential(
            nn.Conv1d(282 if ek else 100, d // 2, 5, padding=2),
            nn.BatchNorm1d(d // 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv1d(d // 2, d, 3, padding=1, stride=2),  # 64 kare -> 32
            nn.BatchNorm1d(d),
            nn.GELU(),
            nn.Conv1d(d, d, 3, padding=1),
            nn.BatchNorm1d(d),
            nn.GELU(),
        )
        frekans = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        aci = torch.arange(32.0)[:, None] * frekans
        self.register_buffer("pe", torch.stack([aci.sin(), aci.cos()], -1).flatten(1)[None], persistent=False)
        blok = nn.TransformerEncoderLayer(d, bas, d * 2, drop, "gelu", batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(blok, katman, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.son = nn.Dropout(drop)
        self.out = nn.Linear(d, sinif)

    def forward(self, x):
        h = self.conv(self.oz(x).transpose(1, 2)).transpose(1, 2)
        h = self.transformer(h + self.pe).mean(1)
        return self.out(self.son(self.norm(h)))


def yukle_model(ad):
    kayit = torch.load(KOK / "checkpoints" / f"{ad}.pt", map_location=dev)
    ayar = kayit["ayar"]
    model = Model(len(kayit["state"]["out.bias"]), ayar["d"], ayar["katman"], 4, ayar["drop"], ayar["ek"]).to(dev)
    model.load_state_dict(kayit["state"])
    return model.eval()


@torch.no_grad()
def cikti(model, x):
    """Bütün örneklerin model çıktısı (logit)."""
    model.eval()
    parcalar = [torch.tensor(x[i : i + 1024], device=dev, dtype=torch.float32) for i in range(0, len(x), 1024)]
    return torch.cat([model(p) for p in parcalar])


def tahmin(model, x):
    """226 kelimenin olasılığı, "işaret değil" çıktısı yok sayılarak."""
    return cikti(model, x)[:, :226].softmax(1).cpu().numpy()


def tahmin_tam(model, x):
    """226 kelimenin olasılığı; "işaret değil" payı düşülmediği için toplamı 1'den az olabilir."""
    return cikti(model, x).softmax(1)[:, :226].cpu().numpy()


def ayarlari_oku():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ad", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--d", type=int, default=256, help="model genişliği")
    ap.add_argument("--katman", type=int, default=2)
    ap.add_argument("--drop", type=float, default=0.1)
    ap.add_argument("--ek", action="store_true", help="el şekli ve hareket özellikleri")
    ap.add_argument("--mixup", type=float, default=0.0)
    ap.add_argument("--sozluk", choices=["yok", "yari", "tam"], default="yok")
    ap.add_argument("--sozluk_kat", type=int, default=8, help="sözlük videolarının epoch başına tekrarı")
    ap.add_argument("--diger", type=int, default=0)
    ap.add_argument("--red", type=int, default=0)
    ap.add_argument("--akis_n", type=int, default=24000, help="epoch başına akış parçası")
    ap.add_argument(
        "--oov", choices=["yari", "tam"], default="yari", help="AUTSL dışı kelimelerin ne kadarı eğitime girsin"
    )
    ap.add_argument("--canli", action="store_true", help="canlı kullanım koşullarıyla artırma")
    ap.add_argument("--val_dahil", action="store_true")
    ap.add_argument("--ogretmen", default="", help="damıtma için virgülle ayrılmış model adları")
    ap.add_argument("--max_adim", type=int, default=0, help="yalnızca hız ölçümü: bu kadar adımdan sonra dur")
    return ap.parse_args()


class Veri:
    """Eğitim havuzu ve her epoch'ta hangi örneklerin kaç kez kullanılacağı."""

    def __init__(self, a):
        self.a = a
        egitim, self.val = yukle("train"), yukle("val")
        self.sozluk = yukle("sozluk") if (KOK / "data/onbellek/sozluk.npz").exists() else bos_sozluk()
        kumeler = [egitim, self.val] if a.val_dahil else [egitim]
        autsl = sum(len(k["y"]) for k in kumeler)
        kumeler.append(self.sozluk)
        for bolum in ("train", "val") if a.val_dahil else ("train",):
            kumeler += [yukle(f"{ad}_{bolum}") for ad in ("akis", "akis2")[: a.red]]
        self.havuz = Havuz(kumeler, a.canli)

        y = self.sozluk["y"]
        cift_kelime = np.isin(y, np.arange(0, 226, 2))
        self.sozluk_olcum = (y < 226) & ~cift_kelime  # "yari" seçilince eğitime girmeyen kelimeler
        secilen = np.zeros(len(y), bool)
        if a.sozluk != "yok":
            secilen = (y < 226) & (cift_kelime if a.sozluk == "yari" else True)
        self.liste = np.concatenate(
            [
                np.arange(autsl),
                np.repeat(autsl + np.where(secilen)[0], a.sozluk_kat),
                np.repeat(autsl + np.where(y >= 226)[0], a.diger),
            ]
        )
        self.sinif = int(y.max()) + 1 if a.diger else 226 + (a.red > 0)
        if a.red:
            # AUTSL dışı kelimeler de "işaret değil" sayılır; tek numaralılar ölçüm için ayrılır.
            self.havuz.y = torch.where(self.havuz.y >= RED, RED, self.havuz.y)
            bilinmeyen = (y >= 226) & ((y % 2 == 0) | (a.oov == "tam"))
            self.liste = np.concatenate([self.liste, autsl + np.where(bilinmeyen)[0]])
            self.ilk_akis = autsl + len(y)
            self.akis_sayisi = len(self.havuz.y) - self.ilk_akis

    def epoch_sirasi(self, rng):
        liste = self.liste
        if self.a.red:
            secilen = rng.choice(self.akis_sayisi, min(self.a.akis_n, self.akis_sayisi), replace=False)
            liste = np.concatenate([liste, self.ilk_akis + secilen])
        return torch.tensor(rng.permutation(liste), device=dev)

    def olc(self, model):
        """Doğrulama ve sözlük doğrulukları (%). --val_dahil ile eğitilen modelde val başarı ölçüsü değildir."""
        girdiler = {ad: k for ad, k in (("val", "sabit"), ("ayna", "ayna"), ("karma", "karma")) if k in self.val}
        s = {ad: (tahmin(model, self.val[k]).argmax(1) == self.val["y"]).mean() for ad, k in girdiler.items()}
        if self.sozluk_olcum.any():
            sirali = tahmin(model, self.sozluk["sabit"][self.sozluk_olcum]).argsort(1)[:, ::-1]
            gercek = self.sozluk["y"][self.sozluk_olcum][:, None]
            s["sozluk1"] = (sirali[:, :1] == gercek).any(1).mean()
            s["sozluk5"] = (sirali[:, :5] == gercek).any(1).mean()
        return {k: round(100 * float(v), 2) for k, v in s.items()}


def mixup(x, hedef, alfa, rng):
    oran = float(rng.beta(alfa, alfa))
    es = torch.randperm(len(x), device=dev)
    return oran * x + (1 - oran) * x[es], oran * hedef + (1 - oran) * hedef[es]


def damitma_kaybi(kayip, z, x, ogretmenler):
    with torch.no_grad():
        q = sum((o(x)[:, :226] / 2).softmax(1) for o in ogretmenler) / len(ogretmenler)
    return 0.3 * kayip - 0.7 * 4 * (q * (z[:, :226] / 2).log_softmax(1)).sum(1).mean()


@torch.no_grad()
def ortalamayi_guncelle(ortalama, model, adim):
    """EMA: ağırlıkların kayan ortalaması; ölçüm ve kayıt bununla yapılır."""
    tut = min(0.999, (1 + adim) / (10 + adim))
    for o, m in zip(ortalama.state_dict().values(), model.state_dict().values()):
        if o.is_floating_point():
            o.lerp_(m, 1 - tut)
        else:
            o.copy_(m)


def main():
    a = ayarlari_oku()
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(a.seed)
    veri = Veri(a)

    model = Model(veri.sinif, a.d, a.katman, 4, a.drop, a.ek).to(dev)
    ortalama = Model(veri.sinif, a.d, a.katman, 4, a.drop, a.ek).to(dev)
    ortalama.load_state_dict(model.state_dict())
    ogretmenler = [yukle_model(o) for o in a.ogretmen.split(",") if o]

    matrisler = [p for p in model.parameters() if p.ndim > 1]
    digerleri = [p for p in model.parameters() if p.ndim <= 1]  # bias ve normalizasyon küçültülmez
    gruplar = [{"params": matrisler, "weight_decay": a.wd}, {"params": digerleri, "weight_decay": 0}]
    opt = torch.optim.AdamW(gruplar, lr=a.lr, fused=dev == "cuda")
    # Akış parçaları da sayılmalı; sayılmazsa öğrenme hızı eğitimin ortasında sıfıra inip yeniden yükselir.
    ornek = len(veri.epoch_sirasi(np.random.default_rng(0)))
    toplam_adim = a.epochs * (ornek // a.batch)
    isinma = max(1, min(1000, toplam_adim // 10))

    def hiz_carpani(i):
        return min(1, (i + 1) / isinma) * 0.5 * (1 + math.cos(math.pi * i / toplam_adim))

    plan = torch.optim.lr_scheduler.LambdaLR(opt, hiz_carpani)
    parametre = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{a.ad}: {ornek} ornek/epoch, {veri.sinif} sinif, {parametre:.2f} M parametre", flush=True)

    basla, adim, gecmis = time.time(), 0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        sira = veri.epoch_sirasi(rng)
        toplam_kayip = 0.0
        for b in range(0, len(sira) - a.batch + 1, a.batch):
            x, y = veri.havuz.ver(sira[b : b + a.batch])
            hedef = F.one_hot(y, veri.sinif).float() * 0.9 + 0.1 / veri.sinif
            if a.mixup:
                x, hedef = mixup(x, hedef, a.mixup, rng)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                z = model(x)
            z = z.float()
            kayip = -(hedef * z.log_softmax(1)).sum(1).mean()
            if ogretmenler:
                kayip = damitma_kaybi(kayip, z, x, ogretmenler)
            opt.zero_grad()
            kayip.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            plan.step()
            adim += 1
            toplam_kayip += kayip.detach()
            ortalamayi_guncelle(ortalama, model, adim)
            if a.max_adim and adim >= a.max_adim:
                print("sn/adim", (time.time() - basla) / adim)
                return
        if ep % 10 == 0 or ep in (1, a.epochs):
            sonuc = veri.olc(ortalama)
            gecmis.append({"ep": ep, **sonuc})
            ort_kayip = float(toplam_kayip) / (len(sira) // a.batch)
            print(f"ep {ep:3d} kayip {ort_kayip:.3f} {sonuc} {time.time() - basla:.0f}sn", flush=True)

    # Son ortalama ağırlık kaydedilir; val'e bakıp epoch seçilmez.
    agirlik = {k: v.cpu() for k, v in ortalama.state_dict().items()}
    if not a.red:
        for k in ("out.weight", "out.bias"):
            agirlik[k] = agirlik[k][:226].clone()
    torch.save({"state": agirlik, "ayar": vars(a), "sonuc": gecmis[-1]}, KOK / "checkpoints" / f"{a.ad}.pt")
    kayit = {"ayar": vars(a), "gecmis": gecmis, "sure": round(time.time() - basla)}
    (KOK / "loglar" / f"{a.ad}.json").write_text(json.dumps(kayit, indent=1))
    print("BITTI", a.ad, gecmis[-1], flush=True)


if __name__ == "__main__":
    main()
