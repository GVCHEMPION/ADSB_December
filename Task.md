<span><h2>О задаче</h2>

<p>Команда Авито хочет понять, сколько покупатели готовы платить за товар, если изначальная цена им не подошла и они предлагают свою цену продавцу. Из объявления нам известна цена, указанная продавцом. В чате покупатель может предложить свою цену и потом несколько раз её поменять в ходе торга. Если продавец и покупатель не смогли договориться по цене, мы могли бы извлечь максимальную цену от покупателя из диалога и помочь найти варианты в его ценовом диапазоне или, если торг по товару слишком частый, предложить продавцу снизить цену.</p>

<p>Для каждого диалога найдите максимальную цену, за которую покупатель готов купить товар или услугу. Это может быть прямое предложение, названный покупателем бюджет или сумма, которую он считает для себя приемлемой. Если покупатель назвал несколько подходящих цен, выберите самую высокую из них. Для диапазона берите верхнюю границу.</p>

<p>Учитывайте только цену, которую покупатель сам предложил или обозначил как приемлемую. Например, покупатель спросил «Торг возможен?», продавец ответил «За 14 тысяч отдам», а покупатель написал «Дорого». Ответ — <code>NONE</code>: покупатель своей суммы не назвал. Если он ответил «У меня максимум 12 тысяч», верните <code>12 тысяч</code>. Предложение покупателя учитывается и в том случае, если продавец отказался или перестал отвечать. Сумма скидки, стоимость доставки и доплата при обмене сами по себе ценой покупки не считаются.</p>

<p>Верните цену так, как она написана в сообщении. Из «Ну максимум 13 тысяч» нужно вернуть <code>13 тысяч</code>, из «За 12,5к заберу» — <code>12,5к</code>. Сохраните регистр, пробелы внутри суммы, валюту и обозначение разрядности. Слова «за», «до», «максимум», пробелы по краям и завершающий знак вопроса в ответ не включайте. Если подходящей цены нет, верните <code>NONE</code>.</p></span>

<span><h2>Входные данные</h2>

<p>Вам даны три CSV-файла в кодировке UTF-8. Одна строка соответствует одному диалогу.</p>

<ul>
	<li><code>train.csv</code> — 19 876&nbsp;диалогов с разметкой для обучения.</li>
	<li><code>val.csv</code> — 3&nbsp;621 диалогов с разметкой для локальной оценки качества.</li>
	<li><code>test.csv</code> — 3&nbsp;349&nbsp;диалогов, для которых нужно получить предсказания.</li>
</ul>


<p>Во всех файлах есть три поля.</p>

<ul>
	<li><code>chat_id</code> — строковый идентификатор диалога.</li>
	<li><code>vertical</code> — категория объявления на Авито: <code>Goods</code> (товары), <code>Transport</code> (транспорт), <code>Realty</code> (недвижимость) или <code>Services</code> (услуги).</li>
	<li><code>payload</code> — JSON-массив сообщений в порядке отправки. У каждого сообщения есть поле <code>text</code> с текстом реплики и поле <code>side</code>: <code>false</code> означает покупателя, <code>true</code> — продавца. После чтения CSV массив сообщений в Python можно получить вызовом <code>json.loads(payload)</code>.</li>
</ul>

<p>В <code>train.csv</code> и <code>val.csv</code> есть дополнительная колонка <code>target</code>. В ней записан текст цены или <code>NONE</code>. В <code>test.csv</code> колонка <code>target</code> отсутствует.</p>

<p><strong>Пример содержимого поля payload после чтения CSV</strong></p>

<pre style="position: relative;"><code data-highlighted="yes" class="hljs language-json"><span class="hljs-punctuation">[</span>
  <span class="hljs-punctuation">{</span><span class="hljs-attr">"side"</span><span class="hljs-punctuation">:</span> <span class="hljs-literal"><span class="hljs-keyword">false</span></span><span class="hljs-punctuation">,</span> <span class="hljs-attr">"text"</span><span class="hljs-punctuation">:</span> <span class="hljs-string">"За 12 тысяч заберу."</span><span class="hljs-punctuation">}</span><span class="hljs-punctuation">,</span>
  <span class="hljs-punctuation">{</span><span class="hljs-attr">"side"</span><span class="hljs-punctuation">:</span> <span class="hljs-literal"><span class="hljs-keyword">true</span></span><span class="hljs-punctuation">,</span> <span class="hljs-attr">"text"</span><span class="hljs-punctuation">:</span> <span class="hljs-string">"Могу за 14."</span><span class="hljs-punctuation">}</span><span class="hljs-punctuation">,</span>
  <span class="hljs-punctuation">{</span><span class="hljs-attr">"side"</span><span class="hljs-punctuation">:</span> <span class="hljs-literal"><span class="hljs-keyword">false</span></span><span class="hljs-punctuation">,</span> <span class="hljs-attr">"text"</span><span class="hljs-punctuation">:</span> <span class="hljs-string">"Ну максимум 13 тысяч."</span><span class="hljs-punctuation">}</span>
<span class="hljs-punctuation">]</span></code><button class="copy-code-btn st-button_style_none copy-code-btn__code-block" type="button" title="Скопировать код"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                      <path d="M19.2 3H10.2C9.2073 3 8.4 3.8073 8.4 4.8V8.4H4.8C3.8073 8.4 3 9.2073 3 10.2V19.2C3 20.1927 
                      3.8073 21 4.8 21H13.8C14.7927 21 15.6 20.1927 15.6 19.2V15.6H19.2C20.1927 15.6 21 14.7927 21 13.8V4.8C21 3.8073 
                      20.1927 3 19.2 3ZM4.8 19.2V10.2H13.8L13.8018 19.2H4.8ZM19.2 13.8H15.6V10.2C15.6 9.2073 14.7927 8.4 13.8 8.4H10.2V4.8H19.2V13.8Z" fill="#777777"></path>
                  </svg>
                  </button></pre>

<p>Для этого чата <code>target</code> равен <code>13 тысяч</code>.</p></span>

<span><h2>Формат ответа</h2>

<p>Подготовьте файл <code>answer.csv</code> в кодировке UTF-8 с разделителем «запятая» и заголовком <code>chat_id,target_price</code>. Для каждого <code>chat_id</code> из <code>test.csv</code> нужна ровно одна строка. Порядок строк произвольный. Сохраните идентификаторы как строки.</p>

<p>В колонке <code>target_price</code> укажите предсказанный фрагмент цены или <code>NONE</code> заглавными буквами. Пустое поле считается ошибкой формата. Если внутри цены есть запятая, заключите поле в двойные кавычки при записи CSV.</p>

<h3><strong>Пример answer.csv</strong></h3>

<pre style="position: relative;"><code data-highlighted="yes" class="hljs language-sql">chat_id,target_price
<span class="hljs-number">007</span>,<span class="hljs-number">13</span> тысяч
<span class="hljs-number">008</span>,<span class="hljs-keyword">NONE</span>
<span class="hljs-number">012</span>,"12,5к"</code><button class="copy-code-btn st-button_style_none copy-code-btn__code-block" type="button" title="Скопировать код"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                      <path d="M19.2 3H10.2C9.2073 3 8.4 3.8073 8.4 4.8V8.4H4.8C3.8073 8.4 3 9.2073 3 10.2V19.2C3 20.1927 
                      3.8073 21 4.8 21H13.8C14.7927 21 15.6 20.1927 15.6 19.2V15.6H19.2C20.1927 15.6 21 14.7927 21 13.8V4.8C21 3.8073 
                      20.1927 3 19.2 3ZM4.8 19.2V10.2H13.8L13.8018 19.2H4.8ZM19.2 13.8H15.6V10.2C15.6 9.2073 14.7927 8.4 13.8 8.4H10.2V4.8H19.2V13.8Z" fill="#777777"></path>
                  </svg>
                  </button></pre>

<h3>Как Stepik оценивает качество</h3>

<p>Проверяющая программа сопоставляет предсказания с эталоном по <code>chat_id</code>. Цена засчитывается, если после чтения CSV текст предсказания посимвольно совпал с эталонной ценой. Например, для эталона <code>12,5к</code> ответ <code>12,5к</code> засчитывается, а <code>12500</code> считается ошибкой.</p>

<p>Для каждой вертикали отдельно считаем F1 по точному совпадению текста цены: F1 = 2 × C / (P + T). Здесь P — число диалогов, для которых решение вернуло цену, T — число диалогов с ценой в эталоне, C — число диалогов, где решение вернуло цену и её текст посимвольно совпал с эталоном. Если с обеих сторон стоит <code>NONE</code>, ни один счётчик не меняется. Если цена указана с обеих сторон, но текст различается, P и T увеличиваются на один, а C остаётся прежним.</p>

<p>Итоговая метрика — макро-F1 по вертикалям: (F1<sub>Goods</sub> + F1<sub>Transport</sub> + F1<sub>Realty</sub> + F1<sub>Services</sub>) / 4. Каждая вертикаль имеет вес 25%. В каждой вертикали теста есть диалоги с ценой.</p>

<h3><strong>Пример расчёта для раздела «Товары»</strong></h3>

<div class="table-scroll"><table>
	<thead>
		<tr>
			<th>Диалог</th>
			<th>Эталон</th>
			<th>Ваш ответ</th>
			<th>Что засчитается</th>
		</tr>
	</thead>
	<tbody>
		<tr>
			<td>007</td>
			<td>13 тысяч</td>
			<td>13 тысяч</td>
			<td>Точная цена</td>
		</tr>
		<tr>
			<td>008</td>
			<td>NONE</td>
			<td>1 лям</td>
			<td>Лишняя цена</td>
		</tr>
		<tr>
			<td>009</td>
			<td>8.5к</td>
			<td>8к</td>
			<td>Неверная цена</td>
		</tr>
		<tr>
			<td>010</td>
			<td>шесть сотен</td>
			<td>NONE</td>
			<td>Пропуск цены</td>
		</tr>
		<tr>
			<td>011</td>
			<td>NONE</td>
			<td>NONE</td>
			<td>Верный NONE</td>
		</tr>
	</tbody>
</table></div>

<p>В эталоне цена есть в трёх диалогах (T = 3). Решение тоже вернуло три цены (P = 3), но точно совпала только одна (C = 1). Балл за товары равен 2 × 1 / (3 + 3) = 1/3. В строке 009 обе суммы участвуют в подсчёте P и T. Строка 011 не меняет ни один счётчик.</p>

<p>Допустим, за транспорт, недвижимость и услуги решение получило 1; 0,5 и 0,5. Тогда итоговый балл — (1/3 + 1 + 0,5 + 0,5) / 4 ≈ 0,583. Каждый раздел имеет одинаковый вес, даже если диалогов в нём меньше.</p></span>

Проверка решения осуществляется так: Обработайте индивидуальный набор данных за отведённое время. Загрузите answer.csv, перед отправкой проверьте заголовок, число строк и идентификаторы: например, 007 должно остаться строкой 007. Считаем что есть 6 попыток
