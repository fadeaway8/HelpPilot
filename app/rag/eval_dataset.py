"""24 policy-only cases: no order lookup, refunds, or other side effects."""

_CASES = [
    ('exact', 'SKU-9021 定制款耳机拆封后支持 7 天无理由退货吗？', 'SKU-9021 属于个人定制耳机，非质量问题拆封后不支持 7 天无理由退货。', ['sku-9021-custom']),
    ('exact', 'SKU-9021 确认有制造缺陷后怎么售后？', '凭订单号申请售后检测，确认制造缺陷后提供更换。', ['sku-9021-custom']),
    ('exact', 'SKU-7788 是蓝牙什么版本？', 'SKU-7788 支持蓝牙 5.3。', ['sku-7788-spec']),
    ('exact', 'SKU-7788 单次和带盒续航分别多久？', 'SKU-7788 单次续航 8 小时，配合充电盒总续航 32 小时。', ['sku-7788-spec']),
    ('exact', 'SKU-7788 没用过包装完整，几天内能退？', '未使用且包装完整时，签收后 7 天内可申请无理由退货。', ['sku-7788-spec']),
    ('exact', 'SKU-6600 的容量和 USB-C 最大功率是多少？', '额定容量为 10000mAh，USB-C 最大输出 20W。', ['sku-6600-battery']),
    ('exact', 'SKU-6600 能走航空快递吗？', '不能。SKU-6600 仅支持标准陆运，不支持航空快递。', ['sku-6600-battery']),
    ('exact', 'SKU-6600 发货后几天送达？', '预计 5 至 8 个工作日送达。', ['sku-6600-battery']),
    ('semantic', '我买的那款定制耳机已经拆开了，只是不喜欢了，能退吗？', '如果是 SKU-9021 定制耳机，非质量问题拆封后不支持 7 天无理由退货。', ['sku-9021-custom']),
    ('semantic', '标准款耳机加上充电盒能听多久？', 'SKU-7788 标准耳机配合充电盒总续航 32 小时。', ['sku-7788-spec']),
    ('semantic', '移动电源能不能加急坐飞机送来？', 'SKU-6600 移动电源仅支持标准陆运，不支持航空快递。', ['sku-6600-battery']),
    ('semantic', '这款定制耳机坏了是直接退钱还是换货？', 'SKU-9021 质量问题需凭订单号检测，确认制造缺陷后更换。', ['sku-9021-custom']),
    ('semantic', 'How long does a refund take to show up?', 'Refunds go to the original payment method and take 5-7 business days to appear.', ['refund-policy']),
    ('exact', 'After how many days without tracking movement is a parcel lost?', 'An order with no tracking movement for 10 or more days qualifies as lost.', ['refund-policy', 'lost-missing-packages']),
    ('semantic', 'It says delivered but there is nothing at my door. What now?', 'Check with neighbors and the building office, then wait 48 hours because packages can be scanned early.', ['lost-missing-packages']),
    ('exact', 'What are the standard and express shipping times?', 'Standard shipping takes 3-5 business days and express takes 1-2 business days.', ['shipping-delivery']),
    ('semantic', 'I changed my mind but the package already shipped. Can I cancel?', 'Shipped orders cannot be cancelled; refuse delivery or start a return instead.', ['order-cancellation']),
    ('semantic', 'Can I send back a gift card?', 'Gift cards cannot be returned.', ['returns-exchanges']),
    ('exact', 'What do I need for a warranty claim?', 'Provide the order number and a description of the defect. Manufacturing defects are handled with a replacement.', ['warranty']),
    ('semantic', 'I dropped my electronics. Is the damage covered?', 'Accidental damage is not covered by the limited warranty.', ['warranty']),
    ('semantic', 'Can an agent change my saved credit card?', 'Support agents cannot view or change stored card details. Update the payment method from Account Settings.', ['account-payment']),
    ('exact', 'When is customer support open?', 'Support is open 9am-6pm ET, Monday to Friday.', ['contact-escalation']),
    ('semantic', 'The carrier lost my parcel. Do I pay for the original shipping?', 'Lost packages qualify for a full refund including original shipping, with no return required.', ['refund-policy']),
    ('exact', 'How long does an authorization hold take to clear?', 'A temporary authorization hold clears in 1-3 business days.', ['account-payment']),
]

TEST_CASES = [
    {'id': f'rag-{i:02}', 'category': category, 'question': question,
     'ground_truth': reference, 'reference_doc_ids': doc_ids}
    for i, (category, question, reference, doc_ids) in enumerate(_CASES, 1)
]
