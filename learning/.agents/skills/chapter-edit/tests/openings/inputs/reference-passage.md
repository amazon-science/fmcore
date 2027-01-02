# Comparing print schedules

Three settings govern when a shop starts printing posters that can share a sheet.

(a) Start each ready order immediately on a separate sheet.
(b) Start immediately, sharing a sheet if compatible orders are already waiting.
(c) Wait briefly for another compatible order, then print the ready orders together. Print even if only one order is ready when the wait ends.

Compare (a) with (b) on the same orders to see what sharing an already-ready sheet changes. Compare (b) with (c) on the same arrival schedule to see what deliberately waiting changes. Keep the printer, group size limit and order of service fixed.

The operator measures a customer's wait in these steps.

1. Start the counter clock when the customer hands in the order.
2. Stop that clock when the posters are ready for pickup.
3. Subtract the start time from the stop time.

The calculation assumes (i) that both events use the same clock and (ii) that the clock runs continuously. If a power cut stops the clock mid-order, condition (ii) fails even when condition (i) holds.

In the accompanying source figure, panel (a) depicts a single ready order and panel (b) depicts two orders. Those letters identify the original panels.

::: {.exercise-mcq correct="B"}

Which interval does the operator measure?

- Printer start to printer stop
- Order received to posters ready
- Posters ready to customer collection
- Order received to printer start

::: {.feedback-correct}
The operator stops the clock when the order is ready for pickup.
:::

::: {.feedback-incorrect}
Printing can begin after the customer has already started waiting.
:::

:::
