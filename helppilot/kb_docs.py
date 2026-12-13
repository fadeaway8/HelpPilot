"""The knowledge base: ~8 policy/FAQ documents.

Kept as plain Python so both the seed script (which embeds them into Chroma) and
tests can import the exact same source text. Each doc has a stable `id` used as
the citation handle the agent surfaces to the user (e.g. "[refund-policy]").
"""
from __future__ import annotations

KB_DOCS: list[dict[str, str]] = [
    # Synthetic product-specific policies for reproducible retrieval evaluation.
    # These rules apply only to the named SKUs, not the general catalog.
    {
        'id': 'sku-9021-custom',
        'title': 'SKU-9021 定制耳机规则（演示）',
        'text': '演示商品 SKU-9021 是个人定制耳机。非质量问题拆封后不支持 7 天无理由退货。'
                '质量问题可凭订单号申请售后检测；确认制造缺陷后提供更换。此规则仅适用于 SKU-9021。',
    },
    {
        'id': 'sku-7788-spec',
        'title': 'SKU-7788 标准耳机参数（演示）',
        'text': '演示商品 SKU-7788 是非定制标准耳机，支持蓝牙 5.3，单次续航 8 小时，'
                '配合充电盒总续航 32 小时。未使用且包装完整时，签收后 7 天内可申请无理由退货。'
                '此规则仅适用于 SKU-7788，不能套用到 SKU-9021 定制耳机。',
    },
    {
        'id': 'sku-6600-battery',
        'title': 'SKU-6600 移动电源与配送（演示）',
        'text': '演示商品 SKU-6600 移动电源额定容量为 10000mAh，USB-C 最大输出 20W，'
                '仅支持标准陆运，不支持航空快递。发货后预计 5 至 8 个工作日送达。',
    },
    {
        "id": "refund-policy",
        "title": "Refund Policy",
        "text": (
            "Refunds are available within 30 days of the delivery date for items in "
            "original condition. Refunds are issued to the original payment method and "
            "take 5-7 business days to appear. "
            "Lost packages: if a carrier marks an order as lost, or an order shows no "
            "tracking movement for 10 or more days, the customer is entitled to a full "
            "refund of the order amount, including original shipping. No return is "
            "required for lost packages. "
            "Refunds above the order amount are never permitted. Partial refunds may be "
            "offered for items damaged in transit at the agent's discretion."
        ),
    },
    {
        "id": "shipping-delivery",
        "title": "Shipping & Delivery",
        "text": (
            "Standard shipping takes 3-5 business days; express takes 1-2 business days. "
            "Orders placed before 2pm ET ship the same business day. Tracking numbers are "
            "emailed once the carrier scans the package. Delivery estimates are not "
            "guarantees; carrier delays do not by themselves qualify an order as lost "
            "until 10 days without a scan have elapsed."
        ),
    },
    {
        "id": "lost-missing-packages",
        "title": "Lost or Missing Packages",
        "text": (
            "If tracking shows 'delivered' but the customer did not receive the package, "
            "advise checking with neighbors and the building office, then wait 48 hours as "
            "packages are sometimes scanned early. If tracking has not updated for 10 or "
            "more days, or the carrier explicitly marks the order 'lost', treat the "
            "package as lost and process a full refund per the Refund Policy. Always "
            "confirm the carrier status with get_tracking before deciding."
        ),
    },
    {
        "id": "returns-exchanges",
        "title": "Returns & Exchanges",
        "text": (
            "Customers may return unused items within 30 days for a full refund or "
            "exchange. Start a return from the Orders page to receive a prepaid label. "
            "Final-sale items and gift cards cannot be returned. Exchanges ship once the "
            "original item is scanned by the return carrier."
        ),
    },
    {
        "id": "order-cancellation",
        "title": "Order Cancellation",
        "text": (
            "Orders can be cancelled for a full refund any time before they ship. Once an "
            "order has shipped it cannot be cancelled; the customer should instead refuse "
            "delivery or start a return. Cancellations are processed immediately and the "
            "hold on the payment method is released within 1-3 business days."
        ),
    },
    {
        "id": "warranty",
        "title": "Warranty",
        "text": (
            "Electronics carry a 1-year limited warranty covering manufacturing defects. "
            "Accidental damage and normal wear are not covered. Warranty claims require "
            "the order number and a description of the defect and are handled as a "
            "replacement, not a cash refund."
        ),
    },
    {
        "id": "account-payment",
        "title": "Account & Payment",
        "text": (
            "We accept major credit cards and store credit. A temporary authorization hold "
            "may appear at checkout and clears in 1-3 business days. We never store full "
            "card numbers. Customers can update their payment method from Account Settings; "
            "support agents cannot view or change stored card details."
        ),
    },
    {
        "id": "contact-escalation",
        "title": "Contact & Escalation",
        "text": (
            "Support hours are 9am-6pm ET, Monday to Friday. Complex billing disputes, "
            "legal threats, safety issues, or any request the agent is not authorized to "
            "resolve must be escalated to a human specialist. Escalations create a ticket "
            "and promise a response within one business day."
        ),
    },
]

# Expanded e-commerce policy, SKU, logistics, invoice, and compliance corpus
# so hybrid retrieval + reranking is evaluated against realistic distractors
# and multi-chunk documents rather than a toy 10-doc set.
_EXTENDED_KB_DOCS: list[dict[str, str]] = [
    {
        "id": "sku-8810-anc-pro",
        "title": "SKU-8810 降噪头戴式耳机规则（演示）",
        "text": "演示商品 SKU-8810 为非定制头戴式降噪耳机，支持主动降噪 42dB 与蓝牙 5.4，单次续航 40 小时。"
                "未拆封且配件齐全可在签收后 15 天内申请退货；已拆封但无质量问题需扣除 10% 整新费。"
                "若存在麦克风啸叫或电池衰减异常，支持 1 年内寄修或更换。",
    },
    {
        "id": "sku-5520-dock",
        "title": "SKU-5520 USB-C 扩展坞说明（演示）",
        "text": "演示商品 SKU-5520 为 11 合 1 USB-C 扩展坞，支持 100W PD 快充透传、双 4K 60Hz 视频输出与千兆网口。"
                "部分旧款笔记本若不支持 DP Alt Mode 将无法输出 HDMI 画面，该兼容性限制不属于硬件故障。"
                "企业批量采购 10 台以上可联系客户经理开具专票并申请阶梯折扣。",
    },
    {
        "id": "sku-4401-charger",
        "title": "SKU-4401 氮化镓充电器规范（演示）",
        "text": "演示商品 SKU-4401 为 65W 三口氮化镓快充头，支持单口 65W 输出及多口智能功率分配。"
                "充电头轻度发热属于正常能量转换现象；若出现外壳鼓包、插脚松动或异响请立即停用并申请换新。"
                "本商品支持普通航空快递配送，无需陆运限制。",
    },
    {
        "id": "sku-3310-mic",
        "title": "SKU-3310 领夹无线麦克风规则（演示）",
        "text": "演示商品 SKU-3310 无线领夹麦克风包含一拖二发射器与充电仓，支持 2.4GHz 低延迟传输与一键降噪。"
                "随机附赠的防风毛套、转接线属于消耗性配件，拆封后非质量问题不支持单独退货。"
                "接收器遗失可在售后商城单独补购，不支持整机免费补发。",
    },
    {
        "id": "sku-2190-watch",
        "title": "SKU-2190 智能运动手表规则（演示）",
        "text": "演示商品 SKU-2190 支持 5ATM 防水与双频 GPS，连续开启运动轨迹记录续航可达 28 小时。"
                "表带属于贴身配件，拆封试戴产生折痕后不支持七天无理由退货；主机硬件故障享受 1 年质保。"
                "浸水损坏前请确认表壳无外力磕碰裂纹，否则不纳入免费保修范围。",
    },
    {
        "id": "price-protection-policy",
        "title": "价保政策与差价退还说明",
        "text": "自订单签收日起 7 天内，若同款同规格自营商品官网公开售价下调，客户可申请一次性价保差价补偿。"
                "限时秒杀、拼团券、员工内购及第三方清仓活动价格不参与价保核对。"
                "价保差价统一退回原支付账户或以等额无门槛代金券发放，审核通过后 1 至 3 个工作日到账。",
    },
    {
        "id": "invoice-vat-policy",
        "title": "电子发票与增值税专用发票开具",
        "text": "所有已付款且未全额退款的订单默认开具电子普通发票，客户可在订单详情页自助下载 PDF 与 OFD 版式文件。"
                "企业用户申请增值税专用发票须在签收后 30 天内提交完整税号、开户行及地址信息。"
                "订单发生全额退款后，原电子发票将自动红冲作废；部分退款则按剩余实付金额重新开具。",
    },
    {
        "id": "vip-membership-benefits",
        "title": "VIP 会员权益与专属售后通道",
        "text": "连续订阅或累计消费满 3 年的 VIP 会员享有每月 2 张免退货运费券、优先工单响应及新品内测资格。"
                "VIP 会员在非定制标准商品签收后可将无理由退货期从 7 天延长至 15 天（保持原包装完好）。"
                "若订单涉及大额异常退款或账户安全风控，仍须通过人工审核节点方可放行。",
    },
    {
        "id": "damaged-in-transit",
        "title": "包裹破损、少件与拒签指引",
        "text": "收货时若发现外包装严重破损、浸湿或封口被撕毁，建议当场拍照留证并选择拒签，同时联系客服登记异常工单。"
                "已签收后发现少件或运输挤压损坏，请在签收后 48 小时内上传开箱视频及快递面单照片以便核赔。"
                "确认物流责任后，客服可安排免费补发或按比例部分退款；无需客户垫付高额退回运费。",
    },
    {
        "id": "customs-international-shipping",
        "title": "Cross-Border & Customs Clearance",
        "text": "International orders may be subject to destination import duties, VAT, or customs inspection fees collected by local authorities. "
                "Customs clearance delays of up to 5 business days do not qualify as carrier loss. "
                "If a customer refuses customs duties and the parcel is returned, outbound shipping fees are deducted from any refund.",
    },
    {
        "id": "split-shipment-policy",
        "title": "Multi-Item Split Shipments",
        "text": "Orders containing both in-stock items and hazardous-battery items (such as 10000mAh power banks) may ship in separate parcels from different warehouses. "
                "Each parcel receives an independent tracking number. "
                "Standard shipping charges apply only once per order regardless of warehouse splits.",
    },
    {
        "id": "lithium-battery-hazmat",
        "title": "Lithium Battery & Air Freight Restrictions",
        "text": "Standalone power banks and high-capacity lithium-ion packs cannot travel on passenger or express air routes under IATA dangerous-goods regulations. "
                "Such items automatically downgrade to ground freight at checkout, adding 2-4 business days to standard transit estimates. "
                "Expedited air shipping refunds apply if express fees were mistakenly charged on a ground-only item.",
    },
    {
        "id": "coupon-partial-refund",
        "title": "Promotional Coupons & Partial Refunds",
        "text": "When an order used a threshold discount coupon (e.g. $20 off $150) and one item is returned, the refund is prorated based on the net paid amount per item. "
                "Expired single-use promo codes cannot be reissued after a voluntary return, whereas store-fault cancellations restore coupon validity within 24 hours.",
    },
    {
        "id": "store-credit-redemption",
        "title": "Store Credit & Gift Card Balance Rules",
        "text": "Store credit issued for goodwill adjustments never expires and applies automatically at checkout before credit card charges. "
                "Orders paid entirely with store credit refund back to store credit within 24 hours rather than 5-7 business days to a bank card. "
                "Gift cards remain non-refundable unless required by local statutory law.",
    },
    {
        "id": "chargeback-dispute-handling",
        "title": "Chargebacks & Billing Disputes",
        "text": "If a customer mentions filing a bank chargeback, credit-card fraud claim, or legal action, automated agents must NOT issue a duplicate refund directly. "
                "Escalate immediately to the billing dispute specialist queue so accounting can reconcile with the payment processor and prevent double payout.",
    },
    {
        "id": "fraud-account-security",
        "title": "Account Takeover & Suspicious Refund Requests",
        "text": "Requests asking to refund a purchase to a different card, third-party bank account, or newly changed email address within 24 hours must be blocked and escalated. "
                "Refunds are strictly returned to the original payment instrument for anti-fraud and PCI-DSS compliance.",
    },
    {
        "id": "address-modification-policy",
        "title": "Shipping Address Changes & Intercepts",
        "text": "Delivery addresses can be edited free of charge while an order remains in processing status. "
                "Once a carrier scan is recorded, address changes require a paid carrier intercept request, which is not guaranteed for rural or PO Box destinations.",
    },
    {
        "id": "return-shipping-fee-rules",
        "title": "Return Shipping Label & Deduction Policy",
        "text": "Defective, wrong-item, or carrier-lost orders qualify for free prepaid return labels with zero deduction. "
                "Voluntary buyer-remorse returns within 30 days incur a flat $6.99 return label fee deducted from the final refund unless covered by VIP free-return benefits.",
    },
    {
        "id": "restocking-fee-exceptions",
        "title": "Opened Electronics & Restocking Assessments",
        "text": "Standard headphones and peripherals returned opened with missing manuals, ear tips, or damaged retail boxes may be subject to an inspection delay of 2 business days. "
                "Factory-sealed returns and verified hardware defects never incur restocking fees.",
    },
    {
        "id": "warranty-replacement-sla",
        "title": "Warranty Diagnostics & Replacement SLA",
        "text": "Approved warranty claims ship an advance or standard replacement unit within 2 business days after defect verification. "
                "Replacement units inherit the remainder of the original 1-year limited warranty or 90 days, whichever is longer.",
    },
    {
        "id": "corporate-bulk-procurement",
        "title": "Business & Bulk Order Support",
        "text": "Business accounts ordering 20+ units qualify for net-30 invoicing, dedicated account managers, and consolidated pallet delivery. "
                "Bulk orders exceeding $2,000 require manager sign-off for cancellations after warehouse allocation.",
    },
    {
        "id": "holiday-peak-sla",
        "title": "Peak Season & Holiday Dispatch Windows",
        "text": "During major shopping festivals and November-December peak weeks, same-day dispatch cutoff moves from 2pm ET to 11am ET. "
                "Carrier tracking scans may lag by up to 36 hours at regional sortation hubs before showing movement.",
    },
    {
        "id": "privacy-pii-handling",
        "title": "Customer Data Privacy & PII Redaction",
        "text": "Support transcripts automatically redact full payment card numbers, personal phone numbers, and unverified external email addresses before archival. "
                "Customers may request GDPR/CCPA data export or deletion tickets through verified account settings.",
    },
    {
        "id": "trade-in-recycling",
        "title": "Electronics Trade-In & Battery Recycling",
        "text": "Customers upgrading audio or desk hardware can mail back eligible used electronics for instant store credit after inspection. "
                "Swollen or physically punctured lithium batteries must NOT be mailed via standard prepaid labels and should be dropped at certified local e-waste centers.",
    },
    {
        "id": "firmware-troubleshooting",
        "title": "Bluetooth Pairing & Firmware Reset Guide",
        "text": "Before approving a wireless audio hardware return for intermittent dropouts, advise forgetting the device in Bluetooth settings, charging the case to 100%, and holding the reset button for 10 seconds. "
                "If audio distortion persists across two host devices, proceed with defect warranty replacement.",
    },
]

KB_DOCS.extend(_EXTENDED_KB_DOCS)
