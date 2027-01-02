Imagine a traveler at a bus stop asking another passenger for directions to the train station. The passenger types the directions in Spanish on the traveler’s phone, and the traveler reads the English translation as it appears. The translation mentions buses 12 and 18, both of which stop here. **Which bus should the traveler board?** The answer comes at the end of the translation with the words “Take the 18 first.”

Suppose you run the PyTorch model that translates the directions. The traveler uses the app’s feedback form to send you the Spanish text and describe the wait for the last words. You replay the traveler’s request alongside 3 other translation requests, using the same arrival times in both tests. In each test, when the GPU becomes free, the traveler’s request is first in line and the other 3 are already waiting. Both tests use the same model and GPU and send each new part of a translation as soon as it is ready.

- (a\) Start with the traveler’s request and finish each translation before starting the next.
- (b\) Start all 4 requests together and generate the next part of every unfinished translation at each step.

Within a reply, the model uses what it has already written to generate the next part. Across replies, it can generate the next part for several people at once. Consider a layer that multiplies each input by the same matrix of weights. With separate requests, each call to the layer needs those weights again. When the layer processes 4 inputs together, it can fetch a weight from the GPU’s main memory and use it for all 4. How often does the GPU actually fetch the same weights from its main memory in each test?

On the phone, you can time the traveler’s wait from sending the Spanish text until “Take the 18 first” appears. On the service, you can time the whole group from the start of processing until the last reply is ready. **Could running several requests together finish the group sooner and still make the person first in line wait longer?**
