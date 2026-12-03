"""Keep the pretrained prefix fixed, reset the fourth block for every fold."""

from .peng import LLTSA


def backbone():
    import openl3
    import tensorflow as tf

    net = openl3.models.load_audio_embedding_model('mel128', 'env', 512, frontend='librosa')
    conv = [i for i, layer in enumerate(net.layers) if isinstance(layer, tf.keras.layers.Conv2D)]
    if len(conv) != 8 or net.input_shape[1:] != (128, 199, 1):
        raise ValueError('Unexpected OpenL3 architecture')
    cut = conv[6]
    prefix = tf.keras.Model(net.input, net.layers[cut-1].output)
    prefix.trainable = False
    tail = tf.keras.Sequential([tf.keras.Input(shape=prefix.output_shape[1:]),
                                *net.layers[cut:]])
    if tail.output_shape[1:] != (512,):
        raise ValueError('Expected 512 OpenL3 features')
    return prefix, tail


def schedule(epoch):
    return .001 * .4 ** (epoch // 2)


def fit(template, x, y, seed):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)
    tail = tf.keras.models.clone_model(template)
    tail.set_weights(template.get_weights())
    classifier = tf.keras.Sequential([tail, tf.keras.layers.Dense(4, activation='softmax')])
    classifier.compile(optimizer=tf.keras.optimizers.Adam(.001), loss='sparse_categorical_crossentropy')
    classifier.fit(x, y, epochs=10, batch_size=32, verbose=0,
                   callbacks=[tf.keras.callbacks.LearningRateScheduler(schedule)])
    embeddings = tail.predict(x, batch_size=32, verbose=0)
    return tail, fit_svm(embeddings, y)


def fit_svm(embeddings, y):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    projection = LLTSA().fit(embeddings)
    reduced = projection.transform(embeddings)
    scale = StandardScaler().fit(reduced)
    svm = SVC(C=6.1, kernel='rbf', gamma=1/(2*2.14**2))
    svm.fit(scale.transform(reduced), y)
    return dict(projection=projection, scale=scale, svm=svm)


def predict(bundle, embeddings):
    reduced = bundle['projection'].transform(embeddings)
    return bundle['svm'].predict(bundle['scale'].transform(reduced))
